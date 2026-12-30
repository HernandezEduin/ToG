"""Check prompt routing with fixed model responses and the shared dataset cards."""
import json
import unittest
from unittest.mock import Mock

from ToG import main_freebase, prompt_list, utils
from theseus.backend import Episode
from theseus.data import KGQA, Graph
from theseus.prompts import resolve_profile


class PromptProfiles(unittest.TestCase):
    def test_auto_from_cards(self):
        for schema, datasets in {
            "general": ["kinship", "metaqa"],
            "wikidata": ["mquake_single", "mquake_multi"],
            "freebase": ["pq", "pql", "cwq_composition"],
        }.items():
            for name in datasets:
                with self.subTest(name=name):
                    card = KGQA / "configs" / "datasets" / f"{name}.json"
                    actual = json.loads(card.read_text())["kg_schema"]
                    self.assertEqual(resolve_profile("auto", actual), schema)
                    self.assertEqual(resolve_profile("general", actual), "general")
        with self.assertRaises(ValueError):
            resolve_profile("auto", "unknown")

    def replay(self, profile, responses):
        client = Mock()
        client.chat.side_effect = [
            ({"message": {"content": text}}, {"status": "success"}) for text in responses
        ]
        client.normalize_usage.return_value = {}
        graph = Graph({("s", "site ID", "A"), ("s", "site ID", "B")}, {}, {})
        args = main_freebase.build_parser().parse_args(["--width", "2", "--depth", "1"])
        output = Episode(graph, client, profile).search("Which site?", "s", args)
        self.assertIsNone(utils.local_backend.get())
        return [call.args[0] for call in client.chat.call_args_list], output

    def test_general_all_stages_and_search_parity(self):
        replies = ["{site ID (Score: 1.0)}", "0.1, 0.9", "{Yes} {B}"]
        prompts, output = self.replay("general", replies)
        self.assertIn("Select the 2", prompts[0])
        self.assertIn("Relations: site ID\nA:", prompts[0])
        self.assertIn("Relation: site ID\nEntities: A; B\nScore:", prompts[1])
        self.assertIn("Start with exactly one {Yes} or {No}", prompts[2])
        self.assertIn("('s', 'site ID', 'B')", prompts[2])
        self.assertNotIn("Brahui", "".join(prompts))
        self.assertEqual(output["beams"][0][0]["to"], "B")
        other, baseline = self.replay("freebase", replies)
        self.assertIn("Brahui", other[0])
        self.assertEqual(output["beams"], baseline["beams"])
        self.assertEqual(output["results"], baseline["results"])
        partial, result = self.replay("general", ["invalid", "{B}"])
        self.assertEqual(result["answer_stage"], "half_stop")
        self.assertIn("If you cannot answer", partial[-1])
        self.assertNotIn("Q: {}", partial[-1])

    def test_wikidata_templates_and_shared_depth_fallback(self):
        replies = ["{site ID (Score: 1.0)}", "0.1, 0.9", "{No}", "{B}"]
        prompts, result = self.replay("wikidata", replies)
        self.assertTrue(prompts[0].startswith(prompt_list.extract_relation_prompt_wiki % (2, 2)))
        self.assertIn("Relations:\n1. site ID", prompts[0])
        self.assertTrue(prompts[1].startswith(
            prompt_list.score_entity_candidates_prompt_wiki.format("Which site?", "site ID")))
        self.assertTrue(prompts[2].startswith(prompt_list.prompt_evaluate_wiki))
        self.assertEqual(result["answer_stage"], "question_only")
        partial, _ = self.replay("wikidata", ["invalid", "{B}"])
        self.assertTrue(partial[-1].startswith(prompt_list.answer_prompt_wiki))
        for profile in ("general", "freebase"):
            other, _ = self.replay(profile, replies)
            self.assertEqual(other[-1], prompts[-1])
