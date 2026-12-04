# ChestAgentBench — Gemini 3.5 Flash Lite with FAISS Workflow Memory

This module extends the `MedRAX-ChestAgentBench` evaluation pipeline with an **online, FAISS-backed Compositional Workflow Memory** for `gemini-3.5-flash-lite`.

## Architecture Overview

```
Task t (Question + Categories + Radiograph)
   │
   ▼
[1. FAISS KNN Retrieval] ──► Retrieve top-K similar workflows (cosine sim + category boost)
   │                         Resolve compositional `sub_workflows` (e.g., W4 -> [W1, W2])
   ▼
[2. Solve with Gemini 3.5 Flash Lite] ──► MedRAX Agent (or Baseline) + Retrieved Workflows
   │
   ▼
[3. Evaluate Prediction]
   ├── FAILURE (pred != gold) ──► Do NOT create workflow (Memory unchanged)
   └── SUCCESS (pred == gold) ──► [4. Workflow Induction LLM] ──► New Workflow W_new
                                                                        │
                                                                        ▼
                                                                 Add to FAISS + workflows.json
```

### Example Memory Progression
| Task | Memory Before | Evaluation | Memory After |
|---|---|---|---|
| Task 1 | Empty | Success | `W1` |
| Task 2 | `W1` | Failure | `W1` |
| Task 3 | `W1` | Success | `W1, W2` |
| Task 4 | `W1, W2` | Success | `W1, W2, W3` |
| Task 5 | `W1, W2, W3` | Success | `W1, W2, W3, W4` (can compose `W1`/`W2`) |

---

## Key Files

- `workflow_schema.py`: `Workflow` & `WorkflowStep` dataclasses with compositional `sub_workflows` resolution (`format_for_prompt`).
- `embedder.py`: Embedding backends (`SentenceTransformerEmbedder` default `all-MiniLM-L6-v2`, `GeminiEmbedder`, and `HashingEmbedder` for offline tests).
- `memory_store.py`: `FAISSWorkflowMemory` using `faiss.IndexFlatIP` on L2-normalized vectors (exact Cosine Similarity) + category Jaccard boost + persistent `faiss.index` and `workflows.json`.
- `prompts.py`: Carefully engineered `WORKFLOW_INDUCTION_SYSTEM_PROMPT` & `build_workflow_induction_prompt` for inducing generalizable, non-memorized, compositional workflows.
- `inducer.py`: `WorkflowInducer` calling `gemini-3.5-flash-lite` in JSON mode on succeeded tasks.
- `run_memory_eval.py`: Online evaluation runner reusing `MedRAX-ChestAgentBench` agent, tools, rate limiter, and quota safety.
- `test_memory.py`: Unit tests for FAISS KNN retrieval, persistence, and compositional workflow formatting.
- `RESEARCH_MEMORY_COMPACTION.md`: Research analysis of memory compaction techniques for Phase 2.

---

## Quick Start

```bash
# Run MedRAX + Gemini 3.5 Flash Lite with FAISS Workflow Memory
python run_memory_eval.py \
  --data-dir /path/to/chestagentbench \
  --output-dir ./results/gemini35_mem_run1 \
  --mode medrax \
  --model gemini-3.5-flash-lite \
  --top-k 3
```

To run unit tests locally (no GPU or API key required):
```bash
python -m unittest test_memory.py -v
```

## V4 pilot: observations and exact-option verification

The existing Colab notebook now has a separate **V4 Pilot** section. Run its setup/configuration cells, then the V4 cells; running the historical V1/V2/V3 evaluations again is unnecessary. On an existing Colab checkout, skip the legacy setup cell that deletes and reclones `/content/THESIS`; the V4 section provides a guarded update instead.

| Arm | Frozen workflow memory | Model stages per question |
|---|---|---|
| A | No | Direct solve (1 call) |
| B | Yes | Direct solve (1 call) |
| C | No | Independent observations, draft, exact-option verification (3 calls) |
| D | Yes, same frozen retrieval as B | Independent observations, memory-assisted draft, exact-option verification (3 calls) |

This is a **development experiment**, not a replication of historical online V1 accuracy. The default split samples 25 evaluation cases from the first 100 development cases using seed 42. Only workflows sourced from the other 75 cases are eligible. Dependencies include both declared sub-workflows and **all retrieved workflows seen during the original source prediction**, because an induction can omit a dependency it still saw. Workflows depending transitively on forbidden, missing, or cyclic parents are excluded. The source V1 database and prediction trace are read-only, and there is no online induction or evaluation-label feedback. The remaining 509 cases are not selected by the default pilot.

For a nonempty bank, preparation requires the original V1 `predictions.jsonl` to establish this provenance. It is discovered beside `memory_db/` by default; use `--source-predictions` for another location. Conservative provenance filtering can remove many workflows. Inspect the retained count before spending quota; do not interpret this bank as the original online V1 bank.

`run_verification_pilot.py` is separate from the original evaluation runner. It uses the current `google-genai` SDK and inherits the existing Gemini/Vertex authentication environment. Preparation and analysis do not make model API calls. Retrieval uses V1's workflow representation, sentence-transformer cosine scoring and category bonus, performing exact scoring over the small frozen bank without writing an index or the source database. The embedder model may be downloaded on the first retrieval run. The hashing backend is only an offline plumbing check, not a scientific replacement for the V1 embedder.

```bash
pip install google-genai Pillow faiss-cpu sentence-transformers

python run_verification_pilot.py prepare \
  --data-dir /content/drive/MyDrive/MedRAX_Thesis/data/chestagentbench \
  --workflows-json /content/drive/MyDrive/MedRAX_Thesis/results_memory/baseline_gemini35_flash_lite_faiss_memory_v1/memory_db/workflows.json \
  --output-dir /content/drive/MyDrive/MedRAX_Thesis/results_memory/verification_pilot_v4_seed42 \
  --dev-cases 100 --eval-cases 25 --seed 42 \
  --model gemini-3.5-flash-lite --provider vertexai \
  --vertex-project thesis-516702 --vertex-location global \
  --temperature 0.2 --top-k 3 --min-sim 0.25 \
  --embedder sentence-transformer

# Paid smoke run: at most two questions per arm and 16 calls this invocation.
python run_verification_pilot.py run \
  --output-dir /content/drive/MyDrive/MedRAX_Thesis/results_memory/verification_pilot_v4_seed42 \
  --arms A B C D --max-questions 2 --max-calls 16

python run_verification_pilot.py analyze \
  --output-dir /content/drive/MyDrive/MedRAX_Thesis/results_memory/verification_pilot_v4_seed42
```

Run again without `--max-questions` and `--max-calls` to continue the full split. Completed stages are reused. Changing experiment inputs/settings requires a different output directory; incompatible resumes fail. The notebook's paid-run switch is initially off so that setup and manifest inspection can run without model charges.

If a model returns invalid structured output, inspect its permanent `failed_stages.jsonl` record. Analysis remains available. Explicitly rerun with `--retry-invalid` (or set `V4_RETRY_INVALID=True` in the notebook) to retry the unfinished failed stage, retaining completed stages and the failure audit. New retry calls still count against the invocation cap. Corrupt or edited journals remain errors; they are not silently discarded. Run only one Colab process against an output directory at a time.

Use C versus A to inspect the verification pipeline's benefit, D versus B for its effect with memory, and D versus C for memory's incremental value. Verification adds calls, so also compare cost and latency; these four arms alone do not establish superiority at equal compute. Interpret clause checks as model judgments, not expert-validated findings. Specialist models, graph memory and fine-tuning are not implemented in this first pilot.

The output directory contains an immutable experiment manifest, selected evaluation rows, filtered workflow bank, saved retrieval contexts, stage traces, predictions and analysis. Inspect exact prompts, image hashes, observations, draft/final answers, option checks and usage in the notebook. Missing images, malformed structured responses and inconsistent output records stop the run rather than being silently counted as valid predictions.

Offline checks:

```bash
python -m unittest test_verification_pilot.py -v
python run_verification_pilot.py --help
```
