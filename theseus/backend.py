"""Transport and output adapters. Search stays in ToG/main_freebase.py."""
import hashlib

import requests
from model.base_llm_client import BaseLLMKGQAClient
from model.model_config import load_model_profile

from ToG import main_freebase, utils
from .prompts import TEMPLATES


class ToGSession(requests.Session):
    def post(self, url, **kwargs):
        # The shared client supplies the user message and all Ollama options.
        payload = kwargs["json"]
        payload["messages"].insert(0, {
            "role": "system",
            "content": "You are an AI assistant that helps people find information.",
        })
        return super().post(url, **kwargs)


def connect(args, context):
    client = BaseLLMKGQAClient(
        args.api_config, model_profile=load_model_profile(args.model_config),
        model_id=args.model_id, context_window=context, seed=args.seed,
        timeout=args.timeout, connect_timeout=args.connect_timeout,
        max_output_tokens=args.max_length, use_think=False,
    )
    client.session.close()
    client.session = ToGSession()
    return client


class Episode:
    def __init__(self, graph, client, prompt_profile="freebase"):
        self.prompts = TEMPLATES[prompt_profile]
        self.graph = graph
        self.client = client
        self.outputs = []
        self.calls = []
        self.beams = []
        self.depth = 0
        self.empty_beam_guard = False

    def generate(self, prompt, temperature, max_tokens, stage):
        self.client.temperature = temperature
        self.client.max_output_tokens = max_tokens
        raw, status = self.client.chat(prompt)
        if status["status"] != "success":
            raise RuntimeError(f"LLM request failed: {status['status']}")
        content = raw["message"]["content"]
        self.calls.append({
            "stage": stage, "depth": self.depth, "temperature": temperature,
            "max_tokens": max_tokens, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "response": content, "elapsed_seconds": status.get("elapsed_time"),
            "done_reason": raw.get("done_reason"), **self.client.normalize_usage(raw),
        })
        return content

    def retain(self, filtered):
        """Observe the already sorted, filtered result. Never rerank or expand it."""
        previous = self.beams[-1] if self.beams else []
        beam = []
        for dest, label, _, source, forward, score in filtered:
            rid = self.graph.ids[label]
            edge = (source, rid, dest) if forward else (dest, rid, source)
            parents = [i for i, item in enumerate(previous) if item["to"] == source]
            if edge not in self.graph.edges or (self.depth > 1 and not parents):
                raise ValueError("Retained edge is missing or disconnected")
            # Upstream collapses duplicate destinations into a dict. Store all
            # compatible parents. Only the diagnostic path uses the first.
            path = previous[parents[0]]["path"] if parents else []
            beam.append({
                "from": source, "to": dest, "edge": edge, "score": score,
                "direction": "->" if forward else "<-", "parents": parents,
                "path": path + [edge],
            })
        self.beams.append(beam)

    def save(self, question, answer, chains):
        self.outputs.append(dict(question=question, results=answer, reasoning_chains=chains.copy()))

    def search(self, question, source, args):
        data = {"question": question, "topic_entity": {source: self.graph.name(source)}}
        token = utils.local_backend.set(self)
        try:
            main_freebase.run([data], "question", args)
        finally:
            utils.local_backend.reset(token)
        if len(self.outputs) != 1:
            raise RuntimeError(f"Upstream emitted {len(self.outputs)} predictions for one question")
        return {
            **self.outputs[0], "calls": self.calls, "beams": self.beams,
            "empty_beam_guard": self.empty_beam_guard,
            "answer_stage": self.calls[-1]["stage"], "search_depth": self.depth,
        }
