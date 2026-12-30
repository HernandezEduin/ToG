"""Run the original ToG Freebase loop with an LLM_KGQA checkout on PYTHONPATH."""
import argparse
import json
import random
from pathlib import Path

from ToG import main_freebase
from .backend import Episode, connect
from .data import KGQA, Dataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--variant", help="Dataset card variant, e.g. filtered, source, annotations")
    parser.add_argument("--data-dir", type=Path, default=KGQA / "data")
    parser.add_argument("--hops", default="n")
    parser.add_argument("--split", choices=("dev", "validation", "test"), default="dev")
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--direction", choices=("both", "outgoing"), default="both")
    parser.add_argument("--api-config", type=Path, default=KGQA / "configs/openwebui_config.json")
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--model-id")
    parser.add_argument("--context-window", type=int)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--connect-timeout", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    upstream = main_freebase.build_parser().parse_args([])
    for field in ("width", "depth", "max_length", "num_retain_entity",
                  "temperature_exploration", "temperature_reasoning"):
        kind = float if field.startswith("temperature") else int
        parser.add_argument("--" + field.replace("_", "-"), type=kind)
    args = parser.parse_args(namespace=upstream)
    for field in ("width", "depth", "max_length", "num_retain_entity", "max_questions",
                  "timeout", "connect_timeout", "context_window"):
        if getattr(args, field) is not None and getattr(args, field) < 1:
            parser.error(f"{field} must be positive")
    if args.num_retain_entity > 20:
        parser.error("num-retain-entity must be <= upstream sampling threshold (20)")
    return args


def main():
    args = parse_args()
    data = Dataset(args)
    random.seed(args.seed)
    if args.output.exists():
        raise FileExistsError(args.output)
    # Validate the requested split before opening an inference connection.
    next(data.rows())
    client = connect(args, data.context)
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        with (args.output / "predictions.jsonl").open("x", encoding="utf-8") as out:
            for row in data.rows():
                episode = Episode(data.for_row(row), client)
                outputs = episode.search(row["Question"], row["Source-Entity"], args)
                record = dict(question_id=row["Question-Number"], source=row["Source-Entity"],
                              outputs=outputs)
                print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
