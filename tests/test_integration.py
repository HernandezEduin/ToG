"""Exercise the real SLM client against loopback-only scripted HTTP endpoints."""
import csv
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from theseus.data import KGQA, Graph
from theseus.evaluate import evaluate, score
from utils.graph_utils import Grapher


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def do_GET(self):
        self.server.routes.append(self.path)
        if self.path == "/api/tags":
            self.reply({"models": [{"model": "qwen3.5:9b"}]})
        else:
            self.reply({"data": [{"id": "qwen3.5:9b"}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if payload.get("keep_alive") == 0:
            return self.reply({})
        self.server.routes.append(self.path)
        self.server.requests.append(payload)
        self.reply({"message": {"content": next(self.server.responses)},
                    "prompt_eval_count": 10, "eval_count": 5})


class Integration(unittest.TestCase):
    def exercise(self, root, backend, annotations=False, profile=None):
        data = root / "pq"
        data.mkdir()
        with (data / "filtered_qa_nhop.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["SplitLabel", "Question-Number", "Question", "Source-Entity",
                             "Answer", "Answer-Entity", "Path", "Hops", "Direction"])
            writer.writerow(["test", "23", "Unselected", "s", "x", "x", "", 1, ""])
            writer.writerow(["dev", "24", "Which town?", "s", "Berlin", "t",
                             "[('s','r1','u'),('t','r2','u')]", 2, "['->','<-']"])
        if not annotations:
            (data / "filtered_triplets.txt").write_text("s\tr1\tu\nt\tr2\tu\n")
        (data / "node_data.csv").write_text("EID,Title\ns,Film\nu,Person\nt,Berlin\n")
        (data / "relation_data.csv").write_text("RID,Title\nr1,director\nr2,born_here\n")
        api = root / "server.json"
        run = root / "predictions"
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            url = f"http://127.0.0.1:{server.server_port}"
            server.requests, server.routes = [], []
            server.responses = iter(["{director (Score: 1.0)}", "{No}",
                                     "{born_here (Score: 1.0)}", "{Yes}. Answer {Berlin}."])
            config = {"backend": backend, "ollama_url": url, "base_url": url, "api_key": "test-secret"}
            api.write_text(json.dumps(config))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                cmd = [sys.executable, "-m", "theseus.run", "--dataset", "pq", "--data-dir", str(root),
                       "--api-config", str(api), "--model-config", str(KGQA / "configs/models/qwen3.5.json"),
                       "--output", str(run)]
                if profile:
                    cmd += ["--prompt-profile", profile]
                if annotations:
                    cmd += ["--variant", "annotations"]
                process = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
                self.assertEqual(process.returncode, 0, process.stderr)
            finally:
                server.shutdown()
                thread.join()
        manifest = json.loads((run / "run.json").read_text())
        self.assertEqual(manifest["settings"]["prompt_profile"], profile or "freebase")
        resolved = "general" if profile == "general" else "freebase"
        self.assertEqual(manifest["settings"]["resolved_prompt_profile"], resolved)
        self.assertEqual(len(manifest["prompt_profile_sha256"]), 64)
        first = server.requests[0]["messages"][1]["content"]
        self.assertIn("Copy each relation" if profile == "general" else "Brahui", first)
        expected = (["/api/tags"] + ["/api/chat"] * 4 if backend == "ollama"
                    else ["/api/models"] + ["/ollama/api/chat"] * 4)
        self.assertEqual(server.routes, expected)
        self.assertEqual([p["options"]["temperature"] for p in server.requests], [0.4, 0, 0.4, 0])
        for payload in server.requests:
            self.assertEqual(payload["messages"][0], {
                "role": "system", "content": "You are an AI assistant that helps people find information."})
            self.assertEqual(payload["messages"][1]["role"], "user")
            self.assertEqual(payload["options"]["seed"], 42)
            self.assertFalse(payload["think"])
        self.assertNotIn("Berlin", server.requests[0]["messages"][1]["content"])
        self.assertNotIn("test-secret", (run / "run.json").read_text())
        result = evaluate(run, root, root / "scores")
        self.assertEqual(result["all"]["questions"], 1)
        metrics = result["hop/2"]["means"]
        self.assertEqual(metrics["total_tokens"], 60)
        for metric in ["PED", "RED", "RTED", "upstream_eval_match"]:
            self.assertEqual(metrics[metric], 0)
        for metric in ["F1_REL", "F1_SG", "terminal_answer", "beam_hit", "generated_em"]:
            self.assertEqual(metrics[metric], 1)
        (run / "predictions.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "count"):
            evaluate(run, root, root / "incomplete")
        (data / "node_data.csv").write_text("EID,Title\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            evaluate(run, root, root / "changed")

    def test_ollama_filtered(self):
        with tempfile.TemporaryDirectory() as root:
            self.exercise(Path(root), "ollama")

    def test_openwebui_annotation_only(self):
        with tempfile.TemporaryDirectory() as root:
            self.exercise(Path(root), "openwebui", True, profile="auto")

    def test_general_overrides_freebase_card(self):
        with tempfile.TemporaryDirectory() as root:
            self.exercise(Path(root), "ollama", profile="general")

    def test_search_and_generation_are_distinct(self):
        g = Graph({("s", "r", "t"), ("s", "r", "u")}, {}, {})
        row = {"Question-Number": "7", "Question": "Who?", "Source-Entity": "s",
               "Answer-Entity": "u", "Answer": "Alice"}
        record = {"question_id": "7", "question": "Who?", "source": "s", "calls": [{}],
                  "answer_stage": "question_only", "results": "{Alice}",
                  "beams": [[{"to": t, "path": [["s", "r", t]]} for t in ("t", "u")]]}
        metrics = score(row, record, g, Grapher(g.edges, True))["metrics"]
        self.assertEqual(metrics["generated_em"], 1)
        self.assertEqual(metrics["terminal_answer"], 0)
        self.assertEqual(metrics["beam_hit"], 1)
        self.assertNotIn("PED", metrics)

    def test_ambiguous_labels_and_direction(self):
        g = Graph({("s", "r", "t"), ("s", "r2", "u")}, {}, {"r": "a", "r2": "a"}, False)
        self.assertEqual(g.neighbors("s", "r", True), ["t"])
        self.assertEqual(g.neighbors("t", "r", False), [])
        self.assertEqual(g.neighbors("s", "a", True), [])

    def test_reconstructed_multi_answer_paths(self):
        g = Graph({("s", "r", "t"), ("s", "r", "u")}, {}, {})
        row = {"Question-Number": "9", "Question": "Who?", "Source-Entity": "s",
               "Answer-Entity": "['t', 'u']", "Path-Key": "['r']"}
        record = {"question_id": "9", "question": "Who?", "source": "s", "calls": [{}],
                  "answer_stage": "reasoning", "results": "{Yes} {u}",
                  "beams": [[{"to": "u", "path": [["s", "r", "u"]]}]]}
        result = score(row, record, g, Grapher(g.edges, True))
        self.assertEqual(result["reference_count"], 2)
        self.assertEqual(result["metrics"]["PED"], 0)
