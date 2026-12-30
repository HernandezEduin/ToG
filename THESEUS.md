# Running ToG on Theseus datasets

This branch adapts the [ToG Freebase implementation](https://github.com/DataArcTech/ToG/tree/7ccbb92e17579f934bb778386230de47eca0ab67) to local KG snapshots and local model serving. It runs the search loop in [main_freebase.py](ToG/main_freebase.py). It uses [LLM_KGQA](https://github.com/HernandezEduin/LLM_KGQA/tree/5500b149a7121ec7c472dd874f7661d7fed2d835) for dataset cards, graph indexing, model profiles, the HTTP client, and scoring. The independent search implementation in LLM_KGQA is never invoked.

## Setup

Use a full clone for the upstream regression tests. From the root of this fork, point Python at an adjacent LLM_KGQA checkout with the prepared datasets and the usual private server configuration. The tested LLM_KGQA revision is `5500b149a7121ec7c472dd874f7661d7fed2d835` on `feature/canonical-bidirectional-navigation`. Use Python 3.12 and the SLM environment. This runner needs pandas, requests and tqdm. The original CLI retains its original dependencies.

```bash
git switch feature/theseus-local-backend
export KGQA="$(cd ../LLM_KGQA && pwd)"
export PYTHONPATH="$KGQA${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -v
```

The tests use scripted responses and local HTTP servers. They require no model, API key, GPU, benchmark download or SPARQL service. If the base commit is unavailable in a shallow clone, set `TOG_REFERENCE` to a clean checkout of the pinned ToG revision.

For inference the shared client reads `$KGQA/configs/openwebui_config.json`. Use `--api-config PATH` for another private config. Direct Ollama supports `{"backend":"ollama","ollama_url":"http://localhost:11434"}`. OpenWebUI uses `{"backend":"openwebui","base_url":"http://localhost:8080","api_key":"YOUR_KEY"}`. Keep credentials outside this repository. Model loading, placement and GPU limits are controlled on the server. Verify the installed model digest, quantization and GPU usage there. A profile describes the expected artifact and cannot attest to the weights behind a server alias.

## First run

Start with a small development split. The example assumes the local Kinship files use the split label `dev`. Use `--split validation` if the file contains that exact label. There is no split fallback.

```bash
RUN=results/kinship-dev-qwen35-smoke
python -m theseus.run \
  --dataset kinship --split dev --max-questions 5 \
  --model-config "$KGQA/configs/models/qwen3.5.json" \
  --output "$RUN"
python -m theseus.evaluate "$RUN"
```

Use a fresh output directory for each run. Other profiles include `gemma4.json` and `ministral-3-instruct-q4.json`. Supply `--model-id` for a server alias. The command reads `$KGQA/data/<dataset>/` by default. Pass the same `--data-dir` to both commands if the snapshots are elsewhere.

| Dataset card | Default variant | Additional variants |
| --- | --- | --- |
| kinship | original | annotations |
| mquake_single, mquake_multi | original | seeds, annotations |
| pq, pql | filtered | source, annotations |
| metaqa | original | none |
| cwq_composition | original | seeds, annotations |

The card selects the paired QA prefix, triplets file, ID columns and context window. The default `--hops n` reads the combined QA CSV. Each row must have a unique Question-Number within the split, a Question and one Source-Entity. The shared-KG search receives only the question and start entity from the row. Gold answers and paths are used in offline evaluation. **The explicit annotations variant is a separate diagnostic** that builds each graph from the released paths and checks them against the answers. Keep its scores separate from shared-KG results.

## Prompt profiles

Pass `--prompt-profile` to `python -m theseus.run`. The default remains `freebase` so existing commands reproduce the original prompt selection. An explicit profile overrides the card on every dataset. With `auto`, the runner reads the card's `kg_schema` field and rejects unknown schemas.

| Profile | Datasets selected by `auto` | Templates |
| --- | --- | --- |
| `general` | Kinship, MetaQA | Schema-independent examples and exact copying of the supplied relation labels |
| `wikidata` | MQuAKE-ST single and multi | Original Wikidata examples and numbered relation candidates |
| `freebase` | PathQuestion, PathQuestion-Large, CWQ-Composition | Original Freebase prompts and formatting |

For a paired comparison with a prior 1024-token Kinship run, use a fresh directory.

```bash
RUN=results/kinship-dev-ministral3-general-smoke-1024
python -m theseus.run \
  --dataset kinship --split dev --max-questions 5 \
  --model-config "$KGQA/configs/models/ministral-3-instruct-q4.json" \
  --prompt-profile general --max-length 1024 --output "$RUN"
python -m theseus.evaluate "$RUN"
```

The [general templates](theseus/prompts.py) use one relation demonstration, one entity-scoring demonstration and five examples each for sufficiency and partial-evidence answers. They allow the model to use its own knowledge. All profiles share the original six question-only examples and the system message.

The profile changes prompt text only. Graph access, scoring, search, stopping and evaluation stay fixed. In particular, `wikidata` runs the official Wikidata prompts through this same local search loop. It leaves the relation parser unchanged. If a model adds a `wiki.relation.` prefix to a plain label, that prediction can still fail lookup.

For reproducibility, `run.json` records `settings.prompt_profile` and `settings.resolved_prompt_profile`, plus hashes of the original template file and the profile module. Each call in `predictions.jsonl` records the rendered user-prompt hash. Older runs without profile fields used Freebase.

## What changed

| Component | Behavior |
| --- | --- |
| Search and prompts | The upstream loop calls its original relation parser, entity scorer, global pruning, reasoning and fallback functions. The prompt file is unchanged. The local runner supports LLM pruning. It sends the original system message and uses free-form output. The default profile preserves the original user messages. |
| Graph | Indexed local triples replace SPARQL. IDs need no Freebase `m.` prefix. Canonical edges retain their stored direction. The default `--direction both` matches the Freebase lookup policy. Use `--direction outgoing` for a directed ablation. |
| Names | Entity titles fall back to IDs. Relations use titles where available unless the dataset card specifies ID display. Ambiguous names and titles containing parser delimiters fall back to IDs. Unsupported relation tokens raise an error. |
| Sampling | Deduplicated KG edges are sorted by the shared index. Python sampling and the backend receive seed 42 by default. SPARQL result order and model sampling may differ across servers. |
| Serving | The local adapter uses the shared Ollama or OpenWebUI client, disables thinking when supported, and fails on transport errors. It adds no parse retries. The client unloads the model on close. |
| Empty beam | When all retained scores are zero before the last depth, upstream saves a fallback then indexes an empty list on the next iteration. Local mode stops after that save and marks `empty_beam_guard`. The original CLI is unchanged on this case. |

Default width and depth are both 3. Exploration uses temperature 0.4 and reasoning uses 0. The output limit is 256 tokens. Upstream samples five entities when a relation has at least 20 candidates. There is no SLM action cap. The upstream reverse-relation filter and preference for the outgoing interpretation of a relation present in both directions still apply. Inspect these effects on MetaQA. The local graph can expose both directions even when ToG prunes one of them.

For comparisons, report the actual direction policy and depth. A depth-3 run cannot retrieve a four-edge path. Report a separate `--depth 4` condition for four-hop MQuAKE-ST. Hold the graph snapshot and backbone fixed when isolating search differences. Choose configurations on development data and reserve the test split for the final comparison.

## Reading the output

- `run.json` records revisions, input and prompt hashes, the profile, resolved model ID and run settings. Use clean checkouts.
- `predictions.jsonl` preserves the original question, results and reasoning_chains fields. It adds the question ID, source, calls, answer stage, depth and retained beams. Each call records a user-prompt hash, response, generation settings and available usage. Treat these records as experiment data.
- `evaluation/scores.jsonl` contains per-question results. `evaluation/summary.json` gives instance means and denominators overall, by question hop, by answer stage and by terminal correctness. Incomplete runs, changed input files and mismatched questions fail evaluation. Use `--output` for a fresh evaluation directory.

| Measure | Interpretation |
| --- | --- |
| generated_em | Match the extracted text to any released answer after case folding and whitespace normalization. The upstream extract_content helper skips a leading braced Yes. Without braces the whole response is used. Missing answer text falls back to mapped gold names. |
| upstream_eval_match | Reproduce the upstream eval.py first-brace and substring rule against the local answer strings. This can select Yes instead of the answer. Keep it distinct from strict matching. |
| terminal_answer | The first retained destination in the final beam belongs to the gold answer set. |
| beam_hit | At least one retained destination in the final beam belongs to the answer set. |
| PED, RTED, RED, F1_SG, F1_REL | Shared reference-based diagnostics on the first retained path. RTED is the shared code key for PED→. Missing references produce unavailable metrics. |
| question_only | The final generation omitted the explored graph. The saved search trace remains available for diagnostics. |

ToG reasons over multiple retained triples. A top-ranked path is a **search diagnostic**. It does not establish which evidence caused generation. Each beam item stores its canonical edge, traversal direction, score and all compatible zero-based parent indices. When upstream merges frontier IDs, the diagnostic follows the first compatible parent. It never selects a predicted path using gold answers. A search that adds no candidates ends with its last retained beam. An explicitly empty beam has no terminal prediction, counts as a miss, and uses an empty path for available fidelity metrics. Navigation behavior is reported only for nonempty paths. The first-ranked path can be wrong even when generation is correct.

## Reproducibility checks

```bash
git diff 7ccbb92e17579f934bb778386230de47eca0ab67 HEAD -- ToG/
python -m unittest discover -s tests -v
```

The parity suite replays the pinned script, the fork's legacy CLI and the local loop. It compares user prompts, temperatures, token limits, saved reasoning chains and answers under fixed inputs. Cases include reverse traversal, invalid output, depth exhaustion, neighborhood sampling and a merged frontier. A separate test reproduces the all-zero crash. Integration tests check both HTTP routes and scoring using synthetic data. These checks do not establish accuracy on real datasets or reproduce the paper's original serving conditions.

Suggested methods description for runs using the defaults

> We evaluated ToG using the authors' Freebase implementation at commit 7ccbb92 with local graph and model-serving adapters. We retained its prompts, LLM pruning, beam search and answer-generation rules. We stopped after the saved fallback when pruning emptied the beam and recorded these events. We evaluated generated answers separately from the first-ranked retained path and final-beam coverage.
