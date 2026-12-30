"""Run the original ToG Freebase loop with an LLM_KGQA checkout on PYTHONPATH."""
import argparse
from contextlib import redirect_stdout, nullcontext
from os import devnull
import json
import random
import subprocess
from pathlib import Path

from tqdm import tqdm

from ToG import main_freebase
from .backend import Episode, connect
from .data import KGQA, Dataset, digest
from .prompts import PROFILES, resolve_profile


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="Show original per-question ToG messages")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--prompt-profile", choices=PROFILES, default="freebase",
                        help="Prompt templates (default: freebase). auto uses the dataset card's kg_schema.")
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


def revision(root):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def manifest(args, data, client):
    settings = {k: v for k, v in vars(args).items() if k not in {
        "LLM_type", "opeani_api_keys", "api_config", "data_dir", "model_config", "output", "verbose"
    }}
    return {
        "upstream": "7ccbb92e17579f934bb778386230de47eca0ab67",
        "fork": revision(Path(__file__).resolve().parents[1]),
        "llm_kgqa": revision(KGQA),
        "settings": {**settings, "variant": data.variant, "context_window": data.context},
        "input_sha256": data.hashes, "model_profile": client.model_profile.to_dict(),
        "model": client.model_choice, "backend": "openwebui" if client.api_key else "ollama",
        "prompt_profile_sha256": digest(Path(__file__).with_name("prompts.py")),
        "prompt_file_sha256": digest(Path(main_freebase.__file__).with_name("prompt_list.py")),
    }


def main():
    args = parse_args()
    data = Dataset(args)
    args.resolved_prompt_profile = resolve_profile(args.prompt_profile, data.schema)
    random.seed(args.seed)
    if args.output.exists():
        raise FileExistsError(args.output)
    # Validate the requested split before opening an inference connection.
    total = sum(1 for _ in data.rows())
    client = connect(args, data.context)
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        metadata = manifest(args, data, client)
        (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        with (args.output / "predictions.jsonl").open("x", encoding="utf-8") as out, \
                open(devnull, "w") as quiet, \
                tqdm(data.rows(), total=total, desc=f"{args.dataset} / {args.split}", unit="question", dynamic_ncols=True) as progress:
            for row in progress:
                episode = Episode(data.for_row(row), client, args.resolved_prompt_profile)
                with (nullcontext() if args.verbose else redirect_stdout(quiet)):
                    result = episode.search(row["Question"], row["Source-Entity"], args)
                record = dict(question_id=row["Question-Number"], source=row["Source-Entity"],
                              **result)
                print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
