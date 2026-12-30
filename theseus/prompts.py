"""Optional prompt profiles for the local runner. Freebase uses the upstream builders."""
from ToG import prompt_list as original


def resolve_profile(requested, schema):
    name = schema if requested == "auto" else requested
    if name not in TEMPLATES:
        raise ValueError(f"Unknown prompt profile {name!r}. Choose an explicit --prompt-profile.")
    return name


class Wikidata:
    """Use the official *_wiki templates and numbered candidate layout."""

    reasoning = original.prompt_evaluate_wiki
    fallback = original.answer_prompt_wiki
    entity = original.score_entity_candidates_prompt_wiki
    answer_suffix = "A: "

    @staticmethod
    def encode_relation(label):
        return "wiki.relation." + label

    @staticmethod
    def decode_relation(label):
        return label.removeprefix("wiki.relation.")

    @staticmethod
    def relation(question, entity, relations, width):
        prefix = original.extract_relation_prompt_wiki % (width, width)
        choices = "\n".join(f"{i}. {Wikidata.encode_relation(label)}" for i, label in enumerate(relations, 1))
        return f"{prefix}{question}\nTopic Entity: {entity}\nRelations:\n{choices}A:"


# The same five independent examples demonstrate sufficiency and answer generation.
# The last field is the answer when the evidence is sufficient.
_EXAMPLES = (
    ("Which city hosts the festival organized by Larch Guild?",
     "('Larch Guild', 'organizes', 'Dawn Fair')",
     "The festival is known, but its host city is missing.", None),
    ("What color is the badge of the team sponsored by Quill?",
     "('Quill', 'sponsors', 'Otters'), ('Otters', 'badge color', 'Amber')",
     "Quill sponsors the Otters, whose badge is amber.", "Amber"),
    ("Who designed the bridge over River Elm?",
     "('River Elm', 'crossed_by', 'Oak Bridge'), ('Oak Bridge', 'opened', '1982')",
     "The opening year does not identify the designer.", None),
    ("Which ocean borders the country that contains Vale Port?",
     "('Vale Port', 'country', 'Portugal')",
     "Vale Port is in Portugal, which borders the Atlantic Ocean.", "Atlantic Ocean"),
    ("Which material is used for the trophy awarded by Maple Club?",
     "('Maple Club', 'awards', 'Finch Cup'), ('Finch Cup', 'weight', '2 kg')",
     "The trophy's weight does not establish its material.", None),
)


def _examples(decide):
    blocks = []
    for question, triples, explanation, answer in _EXAMPLES:
        decision = "{Yes}" if answer else "{No}"
        conclusion = f" The answer is {{{answer}}}." if answer else ""
        response = (decision + " " if decide else "") + explanation + conclusion
        blocks.append(f"Q: {question}\nKnowledge Triplets: {triples}\nA: {response}")
    return "\n\n".join(blocks) + "\n\nQ: "


class General:
    """Schema-independent examples with the original ToG response grammar."""

    @staticmethod
    def relation(question, entity, relations, width):
        return f"""Select the {width} listed relations that best help answer the question.
If fewer are available, select only those available.
Copy each relation exactly as listed, including spaces, punctuation and case.
Do not add prefixes, combine relations or invent new names. Choose each at most once.
Assign decimal scores from 0.0 to 1.0 that sum to 1.0. Return only the scored entries, one per line.
Example with three selections:
Q: Which town hosts the market run by Pine Society?
Topic Entity: Pine Society
Relations: runs; registered in; owns_stall; emblem
A: {{runs (Score: 0.7)}}
{{owns_stall (Score: 0.2)}}
{{registered in (Score: 0.1)}}

Q: {question}
Topic Entity: {entity}
Relations: {"; ".join(relations)}
A: """

    entity = """Score how much each candidate contributes to answering the question.
Give exactly one decimal score from 0.0 to 1.0 per candidate, in the supplied order.
The scores must sum to 1. Return only the comma-separated scores.
Q: Which product sold at the Willow market is made from tea leaves?
Relation: sells
Entities: Bread; Tea; Apples
Score: 0.0, 1.0, 0.0

Q: {}
Relation: {}
Entities: """

    reasoning = """Decide whether the retrieved graph triplets and your own knowledge are sufficient to answer the question.
Start with exactly one {Yes} or {No}. Briefly explain. If yes, end with the answer in braces.
Do not repeat the decision or give another example.

""" + _examples(True)

    fallback = """Answer the question using the retrieved graph triplets and your own knowledge.
Briefly explain and end with the answer in braces. If you cannot answer, say what is missing.

""" + _examples(False)

    answer_suffix = "\nA: "


TEMPLATES = {"freebase": None, "wikidata": Wikidata, "general": General}
PROFILES = (*TEMPLATES, "auto")
