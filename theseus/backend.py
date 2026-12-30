"""Transport and output adapters. Search stays in ToG/main_freebase.py."""
import requests
from model.base_llm_client import BaseLLMKGQAClient
from model.model_config import load_model_profile

from ToG import main_freebase, utils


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
    def __init__(self, graph, client):
        self.graph = graph
        self.client = client
        self.outputs = []

    def generate(self, prompt, temperature, max_tokens):
        self.client.temperature = temperature
        self.client.max_output_tokens = max_tokens
        raw, status = self.client.chat(prompt)
        if status["status"] != "success":
            raise RuntimeError(f"LLM request failed: {status['status']}")
        return raw["message"]["content"]

    def save(self, question, answer, chains):
        self.outputs.append(dict(question=question, results=answer, reasoning_chains=chains.copy()))

    def search(self, question, source, args):
        data = {"question": question, "topic_entity": {source: self.graph.name(source)}}
        token = utils.local_backend.set(self)
        try:
            main_freebase.run([data], "question", args)
        finally:
            utils.local_backend.reset(token)
        return self.outputs
