"""Offline Theseus diagnostics. Requires the same dataset snapshot as inference."""
import argparse
import ast
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from eval.utils import check_string, clean_results, exact_match, extract_content
from kgqa_navigation import (
    get_reference_paths, get_reference_relation_chains, score_path_against_references,
)
from utils.graph_utils import Grapher
from utils.kgqa_data_utils import normalize_answer_entities
from utils.kgqa_navigation_metrics import PATH_FIDELITY_METRICS, score_navigation_behavior
from utils.kgqa_navigation_utils import validate_executed_path

from .data import Dataset, KGQA


def normalized(text):
    return " ".join(text.casefold().split())


def answer_scores(response, answers):
    # Mirror eval/eval.py's numerator and its all-questions denominator.
    legacy = clean_results(response) if check_string(response) else response
    upstream_match = int(not (check_string(response) and legacy == "NULL")
                         and exact_match(legacy, answers))
    # A distinct, stricter measure. The upstream helper skips a leading {Yes}.
    prediction = extract_content(response) if check_string(response) else response
    strict = bool(prediction.strip()) and normalized(prediction) in set(map(normalized, answers))
    return prediction, {"generated_em": int(strict), "upstream_eval_match": upstream_match}


def references(row, grapher, targets):
    paths = get_reference_paths(row)
    chains = get_reference_relation_chains(row, paths)
    directions = ast.literal_eval(row["Direction"]) if row.get("Direction") else None
    source = "released" if paths else None
    if not paths and chains and row["Answer-Entity"].lstrip().startswith("["):
        unique = {}
        for chain in chains:
            for path in grapher.find_paths_by_relation_chain(
                row["Source-Entity"], chain, targets, directions=directions or None
            ):
                unique[tuple(path)] = path
        paths = list(unique.values())
        if paths:
            source = "lazy_relation_chain"
    return paths, chains, directions or None, source


def score(row, record, graph, grapher):
    start = row["Source-Entity"]
    if (record["question_id"], record["source"], record["question"]) != (
            row["Question-Number"], start, row["Question"]):
        raise ValueError("Predictions do not align with QA rows")
    targets = normalize_answer_entities(row["Answer-Entity"])
    if not targets:
        raise ValueError(f"No gold answers for {record['question_id']}")
    answers = normalize_answer_entities(row.get("Answer", "")) or {graph.name(t) for t in targets}
    prediction, metrics = answer_scores(record["results"], [str(a) for a in answers])
    beam = record["beams"][-1] if record["beams"] else []
    top = beam[0] if beam else None
    path = top["path"] if top else []
    terminal = top["to"] if top else None
    for item in beam:
        check = validate_executed_path(item["path"], start, item["to"], graph.edges, graph.both)
        if not check["valid"]:
            raise ValueError(f"Invalid retained path: {check}")
    metrics.update({
        "empty_beam_guard": int(record.get("empty_beam_guard", False)),
        "has_retained_path": int(bool(beam)),
        "terminal_answer": int(terminal in targets),
        "beam_hit": int(any(item["to"] in targets for item in beam)),
        "question_only": int(record["answer_stage"] == "question_only"),
        "llm_calls": len(record["calls"]),
    })
    for key in ("prompt_tokens", "response_tokens", "total_tokens"):
        if all(key in call for call in record["calls"]):
            metrics[key] = sum(call[key] for call in record["calls"])

    paths, chains, directions, source = references(row, grapher, targets)
    fidelity = score_path_against_references(
        path, paths, chains, start_entity=start, bidirectional=graph.both,
        reference_directions=directions,
    )
    if fidelity:
        metrics.update({key: fidelity.get(key) for key in PATH_FIDELITY_METRICS})
    if top:
        reason = "llm_stop" if record["answer_stage"] == "reasoning" else None
        metrics.update(score_navigation_behavior(
            start, path, terminal, targets, graph.index, reason, graph.both
        ))
    return {
        "question_id": record["question_id"], "hops": row.get("Hops"),
        "family_id": row.get("Question-Family-ID"), "answer_stage": record["answer_stage"],
        "generated_answer": prediction, "final_entity": terminal, "predicted_path": path,
        "reference_source": source, "reference_count": len(paths), "metrics": metrics,
    }


class Summary:
    def __init__(self):
        self.n = 0
        self.sums = Counter()
        self.counts = Counter()

    def add(self, metrics):
        self.n += 1
        for key, value in metrics.items():
            if value is not None:
                self.sums[key] += value
                self.counts[key] += 1

    def result(self):
        return {"questions": self.n, "counts": self.counts,
                "means": {k: v / self.counts[k] for k, v in self.sums.items()}}


def evaluate(run, data_dir, output):
    manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
    data = Dataset(argparse.Namespace(**manifest["settings"], data_dir=data_dir))
    if data.hashes != manifest["input_sha256"]:
        raise ValueError("Dataset or card changed since inference")
    grapher = Grapher(data.graph.edges, data.both) if data.graph else None
    groups = defaultdict(Summary)
    output.mkdir(parents=True, exist_ok=False)
    with (run / "predictions.jsonl").open(encoding="utf-8") as stream, (
        output / "scores.jsonl"
    ).open("x", encoding="utf-8") as out:
        for row, line in zip_longest(data.rows(), stream):
            if row is None or line is None:
                raise ValueError("Prediction count differs from selected split. Run incomplete?")
            graph = data.for_row(row)
            sample = score(row, json.loads(line), graph, grapher or Grapher(graph.edges, data.both))
            print(json.dumps(sample, ensure_ascii=False), file=out)
            metrics = sample["metrics"]
            groups["all"].add(metrics)
            groups[f"stage/{sample['answer_stage']}"].add(metrics)
            if sample["hops"]:
                groups[f"hop/{sample['hops']}"].add(metrics)
            groups["terminal_correct" if metrics["terminal_answer"] else "terminal_incorrect"].add(metrics)
    results = {k: v.result() for k, v in groups.items()}
    (output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data-dir", type=Path, default=KGQA / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = evaluate(args.run, args.data_dir, args.output or args.run / "evaluation")
    print(json.dumps(results["all"], indent=2))


if __name__ == "__main__":
    main()
