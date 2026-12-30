"""Replay the pinned upstream script and the adapted loop with identical I/O."""
import importlib
import json
import os
import random
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ToG import main_freebase
from theseus.backend import Episode
from theseus.data import Graph

BASE = "7ccbb92e17579f934bb778386230de47eca0ab67"
ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Where is the director from?"
EDGES = {("m.a", "director", "m.b"), ("m.a", "director", "m.c"),
         ("m.d", "born_here", "m.b")}
DIRECTOR = "{director (Score: 1.0)}"


def script_source(file, original):
    if not original:
        return (ROOT / "ToG" / file).read_bytes()
    if "TOG_REFERENCE" in os.environ:
        return (Path(os.environ["TOG_REFERENCE"]) / "ToG" / file).read_bytes()
    return subprocess.check_output(["git", "show", f"{BASE}:ToG/{file}"], cwd=ROOT)


class Replay:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append((kwargs["messages"], kwargs["temperature"], kwargs["max_tokens"]))
        return {"choices": [{"message": {"content": next(self.responses, "unexpected")}}]}

    def chat(self, prompt):
        self.calls.append((prompt, self.temperature, self.max_output_tokens))
        return {"message": {"content": next(self.responses)}}, {"status": "success"}

    def normalize_usage(self, raw):
        return {}


def scripted_run(edges, replay, width, depth, original=True):
    # Run the real argparse/data/output code. Stand in only for external services
    # and optional dependencies, leaving all search and parsing code intact.
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "data").mkdir()
        (root / "data/cwq.json").write_text(json.dumps([
            {"question": QUESTION, "topic_entity": {"m.a": "m.a"}}
        ]))
        src = root / "ToG"
        src.mkdir()
        for name in ("main_freebase.py", "freebase_func.py", "utils.py", "prompt_list.py"):
            (src / name).write_bytes(script_source(name, original))
        mocks = {
            "openai": SimpleNamespace(ChatCompletion=replay),
            "rank_bm25": SimpleNamespace(BM25Okapi=None),
            "sentence_transformers": SimpleNamespace(util=None, SentenceTransformer=None),
            "SPARQLWrapper": SimpleNamespace(SPARQLWrapper=None, JSON=None), "client": SimpleNamespace(),
        }
        cli = ["main_freebase.py", "--dataset", "cwq", "--width", str(width), "--depth", str(depth)]
        with chdir(src), patch.dict(sys.modules, mocks), patch.object(sys, "argv", cli), \
                patch.object(sys, "path", [str(src)] + sys.path):
            for module in ("freebase_func", "prompt_list", "utils"):
                sys.modules.pop(module, None)
            fb = importlib.import_module("freebase_func")
            fb.id2entity_name_or_type = lambda x: x
            bindings = {}
            for h, r, t in sorted(edges):
                for query, key, value in [
                    (fb.sparql_head_relations % h, "relation", r),
                    (fb.sparql_tail_relations % t, "relation", r),
                    (fb.sparql_tail_entities_extract % (h, r), "tailEntity", t),
                    (fb.sparql_head_entities_extract % (t, r), "tailEntity", h),
                ]:
                    bindings.setdefault(query, []).append({key: {"value": value}})
            fb.execurte_sparql = lambda query: bindings.get(query, [])
            random.seed(42)
            runpy.run_path("main_freebase.py", run_name="__main__")
            return json.loads(Path("ToG_cwq.jsonl").read_text())


class Parity(unittest.TestCase):
    def compare(self, responses, width=1, depth=3, edges=EDGES):
        reference = Replay(responses)
        expected = scripted_run(edges, reference, width, depth)
        legacy = Replay(responses)
        self.assertEqual(scripted_run(edges, legacy, width, depth, False), expected)
        self.assertEqual(legacy.calls, reference.calls)
        client = Replay(responses)
        args = main_freebase.build_parser().parse_args(["--width", str(width), "--depth", str(depth)])
        random.seed(42)
        actual = Episode(Graph(edges, {}, {}), client).search(QUESTION, "m.a", args)
        self.assertEqual(len(reference.calls), len(responses))
        self.assertEqual(client.calls, [(m[1]["content"], t, n) for m, t, n in reference.calls])
        for key in expected:
            self.assertEqual(json.loads(json.dumps(actual[key])), expected[key])
        return actual

    def test_prompts_unchanged(self):
        self.assertEqual(script_source("prompt_list.py", True), script_source("prompt_list.py", False))

    def test_reverse_two_hop(self):
        result = self.compare([DIRECTOR, "0.9 0.1", "{No}", "{born_here (Score: 1.0)}", "{Yes} {m.d}"])
        self.assertEqual(result["beams"][1][0]["edge"], ("m.d", "born_here", "m.b"))
        self.assertEqual(result["beams"][1][0]["direction"], "<-")
        self.assertEqual(result["beams"][1][0]["parents"], [0])

    def test_invalid_relation_half_stop(self):
        result = self.compare(["bad formatting", "{m.c}"])
        self.assertEqual(result["answer_stage"], "half_stop")
        self.assertFalse(result["beams"])

    def test_depth_fallback_preserves_trace(self):
        result = self.compare([DIRECTOR, "invalid", "{No}", "{m.c}"], depth=1)
        self.assertEqual(result["answer_stage"], "question_only")
        self.assertFalse(result["reasoning_chains"])
        self.assertEqual(result["beams"][0][0]["to"], "m.b")

    def test_sampling_threshold_and_pruning(self):
        edges = {("m.a", "director", f"m.{i:02d}") for i in range(20)}
        result = self.compare([DIRECTOR, "0.1 0.2 0.0 0.4 0.3", "{Yes} {m.08}"], width=3, edges=edges)
        self.assertEqual([x["score"] for x in result["beams"][0]], [0.4, 0.3, 0.2])

    def test_zero_beam_guard_is_disclosed(self):
        responses = [DIRECTOR, "0.0 0.0", "{m.c}"]
        upstream = Replay(responses)
        with self.assertRaises(IndexError):
            scripted_run(EDGES, upstream, 1, 3)
        args = main_freebase.build_parser().parse_args(["--width", "1"])
        client = Replay(responses)
        result = Episode(Graph(EDGES, {}, {}), client).search(QUESTION, "m.a", args)
        self.assertEqual(client.calls, [(m[1]["content"], t, n) for m, t, n in upstream.calls])
        self.assertTrue(result["empty_beam_guard"])
        self.assertEqual(result["answer_stage"], "half_stop")
        self.assertEqual(result["results"], "{m.c}")

    def test_merged_frontier(self):
        edges = {("m.a", "director", "m.b"), ("m.a", "actor", "m.b"),
                 ("m.b", "city", "m.c")}
        result = self.compare(["{director (Score: 0.6)} {actor (Score: 0.4)}", "{No}",
                               "{city (Score: 1.0)}", "{Yes} {m.c}"], width=2, edges=edges)
        self.assertEqual(result["beams"][1][0]["parents"], [0, 1])
        self.assertEqual(result["beams"][1][0]["path"][0][1], "director")
