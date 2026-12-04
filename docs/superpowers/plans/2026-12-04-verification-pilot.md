# Verification Pilot Implementation Plan

> For agentic workers: use subagent-driven-development for the isolated runner and notebook tasks, with integration and code review before commit. The user has authorized implementation, commit and push.

**Goal:** Append a runnable V4 pilot to the existing Colab notebook to compare no memory, frozen V1 memory, verification only, and memory plus verification.

**Architecture:** A separate Python CLI prepares a deterministic development-only case split, filters the frozen V1 workflow bank including dependency provenance, validates image inputs, and executes resumable A/B/C/D arms. Verification arms collect independent observations, draft an answer, then compare the draft with the exact answer-option clauses. Original V1/V2/V3 runners and notebook cells remain untouched.

**Tech stack:** Python standard library, Pillow, existing workflow schema and FAISS embedder, Google Gen AI SDK, unittest, Jupyter/Colab JSON.

## Task 1: Runner and offline tests

- [x] Create `ChestAgentBench-Gemini3.5flashlite-Memory/test_verification_pilot.py` first. Verify tests fail because the new runner is absent. Cover deterministic case split, dependency leakage and cycles, image failures, immutable source memory, resume manifest guards, stage/arm routing and offline results analysis with fake model calls.
- [x] Create `ChestAgentBench-Gemini3.5flashlite-Memory/run_verification_pilot.py` with `prepare`, `run`, and `analyze` subcommands. Defaults: first 100 development cases; 25 shuffled evaluation cases; seed 42; all other development cases eligible as memory sources; no online induction or evaluation-gold feedback. Reject any workflow whose transitive dependencies are not from permitted source cases. Include every workflow retrieved by the original source prediction as a conservative dependency, not merely declared `sub_workflows`; require and fingerprint the source predictions for a nonempty bank.
- [x] Persist a content-fingerprinted manifest including selected questions, filtered workflow content, image hashes and settings. Fail on incompatible resume, missing images, invalid model responses and corrupt records; preserve completed stage outputs to resume without unnecessary repeated calls. Log provider usage, elapsed time, prompts, loaded images and model outputs without credentials.
- [x] Support four arms with the same frozen memory and A/B/C/D identities. A/B use one direct solve. C/D use observation, draft and exact-option verification stages. No gold/explanations in model inputs. Store JSONL predictions and a comparison summary.
- [x] Run the new unittest module and CLI `--help`, then run local preparation and analysis without API calls. Confirm the evaluation cases and workflow dependencies are disjoint and original results are unchanged.

## Task 2: Notebook section

- [x] Append `## V4 Pilot` Markdown/code cells to `MedRAX_ChestAgentBench_Memory_Colab.ipynb`, preserving every existing cell and saved output. Use stable unique Colab metadata IDs and empty new execution outputs.
- [x] Include setup checks and Google Gen AI SDK installation, Drive V1-source lookup, editable pilot name/settings, offline `prepare`, manifest inspection and call estimate, an opt-in paid-run cell for A/B/C/D, resumable output paths, `analyze`, paired metrics and a per-question image/response inspector.
- [x] Clearly label frozen memory versus historic online V1, development-only scores, extra verification compute, no specialist/fine-tuned model implementation, and no source-output overwrites.
- [x] Validate notebook JSON and compile new cells through IPython's Colab-compatible input transformer. Check source CLI names against implemented help and exercise offline preparation with the real cached files.

## Task 3: Integration, review and delivery

- [x] Document pilot behavior and commands in the memory README. Review spec compliance, then code quality, and resolve consequential findings.
- Stage only the new runner, its tests, appended notebook, README and this plan. Preserve the user's existing `.gitignore` edits and untracked research/diagnostic reports.
- Commit the reviewed change, push to `origin master` without force, and verify the remote branch contains the commit. Report the commit and how to start the new section, including checks actually executed and the fact that live model calls were not run locally.

## Verification results

The 16 pilot tests and 7 existing memory tests pass. Notebook validation confirms that all 22 original cells, saved outputs and notebook metadata are preserved; 10 new cells are appended and all 7 new code cells compile. Real cached data preparation selects 25 cases / 107 questions and conservatively retains 34 workflows. A fake-provider integration run exercises all four arms for two real questions, caps 16 logical calls, resumes without repeating successful stages, and emits paired D-versus-B and D-versus-C denominators. Original workflow bytes remain unchanged. No paid model inference was performed.
