"""Local dataset and graph access for the upstream Freebase search."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import kgqa_navigation
from utils.graph_utils import build_outgoing_index
from utils.kgqa_navigation_utils import build_annotation_graph

# Serialized reference paths can exceed the csv module's 128 KiB default.
_limit = sys.maxsize
while True:
    try:
        csv.field_size_limit(_limit)
        break
    except OverflowError:
        _limit //= 10

KGQA = Path(kgqa_navigation.__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def titles(path, column):
    if not column or not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row[column]: row["Title"].strip() for row in csv.DictReader(stream)}


def relation_names(ids, labels):
    # ToG's original regex reserves parentheses and semicolons. Keep a
    # one-to-one mapping so repeated display names never merge KG relations.
    unsafe = set("();{}\n\r")
    counts = Counter(labels.get(r) for r in ids)
    names = {}
    for rid in sorted(ids):
        label = labels.get(rid)
        if not label or counts[label] > 1 or (label in ids and label != rid):
            label = rid
        if unsafe.intersection(label):
            label = rid
        if unsafe.intersection(label) or label.strip() != label or label in names:
            raise ValueError(f"Cannot represent relation {rid!r} in ToG's output grammar")
        names[label] = rid
    return names


class Graph:
    def __init__(self, edges, entities, relations, both=True):
        self.edges = edges
        self.entities = entities
        self.both = both
        self.index = build_outgoing_index(edges, bidirectional=both)
        self.ids = relation_names({r for _, r, _ in edges}, relations)
        self.labels = {rid: label for label, rid in self.ids.items()}

    def name(self, entity):
        label = self.entities.get(entity)
        return label if label and label != "UnName_Entity" else entity

    def relations(self, entity):
        heads, tails = [], []
        for h, r, t in self.index.get(entity, ()):
            if entity == h:
                heads.append(self.labels[r])
            if self.both and entity == t:
                tails.append(self.labels[r])
        return heads, tails

    def neighbors(self, entity, relation, head):
        if not head and not self.both:
            return []
        rid = self.ids.get(relation)
        return [t if head else h for h, r, t in self.index.get(entity, ())
                if r == rid and entity == (h if head else t)]


class Dataset:
    def __init__(self, args):
        root = args.data_dir / args.dataset
        card_path = KGQA / "configs" / "datasets" / f"{args.dataset}.json"
        card = json.loads(card_path.read_text(encoding="utf-8"))
        self.schema = card.get("kg_schema")
        self.variant = args.variant or card["default_variant"]
        variant = card["variants"][self.variant]
        self.annotations = variant["graph_source"] == "annotations"
        nav = card["navigation"]
        self.context = args.context_window or nav["context_window"]
        self.both = args.direction == "both"
        prefix = variant["qa_file_prefix"]
        qa = root / ((prefix + "_" if prefix else "") + f"qa_{args.hops}hop.csv")
        nodes, relations = root / "node_data.csv", root / "relation_data.csv"
        self.entities = titles(nodes, nav["entity_id_col"])
        self.relations = ({} if nav["relation_display"] == "id" else
                          titles(relations, nav["relation_id_col"]))
        files = [card_path, qa, nodes, relations]
        self.graph = None
        if not self.annotations:
            path = root / variant["triplets_file"]
            files.append(path)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                edges = {(h, r, t) for h, r, t in csv.reader(stream, delimiter="\t")}
            self.graph = Graph(edges, self.entities, self.relations, self.both)
        self.hashes = {p.name: digest(p) for p in files if p.exists()}
        self.qa = qa
        self.split = args.split
        self.limit = args.max_questions

    def rows(self):
        seen = set()
        with self.qa.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["SplitLabel"] != self.split:
                    continue
                qid = row["Question-Number"]
                if not qid or qid in seen or not row["Source-Entity"] or not row["Question"]:
                    raise ValueError(f"Missing question/source or duplicate question ID {qid!r}")
                seen.add(qid)
                yield row
                if len(seen) == self.limit:
                    break
        if not seen:
            raise ValueError(f"No rows for {self.split!r} in {self.qa}")

    def for_row(self, row):
        if self.graph is not None:
            return self.graph
        # An explicit, separate diagnostic. Never consult the shared graph here.
        edges = build_annotation_graph(row, bidirectional=self.both)
        return Graph(edges, self.entities, self.relations, self.both)
