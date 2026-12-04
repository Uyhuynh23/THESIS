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
