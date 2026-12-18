"""
FAISS Vector Database & KNN Workflow Memory Store
-------------------------------------------------
Manages persistent storage and KNN similarity retrieval of radiology workflows.

Design:
- Index type: `faiss.IndexFlatIP` on L2-normalized embeddings (= exact Cosine Similarity).
- Persistence:
  - `<memory_dir>/faiss.index` : binary FAISS index
  - `<memory_dir>/workflows.json` : ordered list of `Workflow` dicts aligned with FAISS IDs
- Query construction:
  Combines the ChestAgentBench question (with options stripped or kept) and
  task categories so KNN matches structural clinical reasoning patterns.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import faiss
import numpy as np

from embedder import BaseEmbedder
from workflow_schema import Workflow


def build_task_query(question: str, categories: Optional[List[str]] = None) -> str:
    """
    Constructs a clean query string from a ChestAgentBench question & categories
    for FAISS KNN retrieval.
    """
    # Strip multiple-choice option lines (A) ..., B) ...) if desired, keeping clinical stem
    # so retrieval focuses on the clinical task rather than option phrasing noise.
    stem_lines = []
    for line in question.splitlines():
        if re.match(r"^\s*[A-F][\)\.\:]\s+", line):
            break
        stem_lines.append(line)
    stem = " ".join(l.strip() for l in stem_lines if l.strip())
    if not stem:
        stem = question.strip()

    cats_str = ", ".join(categories) if categories else "general"
    return f"Categories: {cats_str} | Clinical Question: {stem}"


class FAISSWorkflowMemory:
    """
    FAISS-backed episodic/procedural workflow memory with KNN retrieval.
    """

    def __init__(
        self,
        memory_dir: str | Path,
        embedder: BaseEmbedder,
        category_boost: float = 0.05,
        dedup_threshold: Optional[float] = None,
    ):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.category_boost = category_boost
        self.dedup_threshold = dedup_threshold

        self.index_path = self.memory_dir / "faiss.index"
        self.store_path = self.memory_dir / "workflows.json"

        self.workflows: List[Workflow] = []
        self.workflow_map: Dict[str, Workflow] = {}
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.embedder.dim)

        self._load_if_exists()

    def __len__(self) -> int:
        return len(self.workflows)

    def next_workflow_id(self) -> str:
        """Generates sequential workflow IDs: W1, W2, W3, ..."""
        return f"W{len(self.workflows) + 1}"

    def _load_if_exists(self) -> None:
        if self.store_path.exists():
            with open(self.store_path, "r", encoding="utf-8") as f:
                raw_list = json.load(f)
            self.workflows = [Workflow.from_dict(item) for item in raw_list]
            self.workflow_map = {w.workflow_id: w for w in self.workflows}

            if self.index_path.exists() and len(self.workflows) > 0:
                loaded_index = faiss.read_index(str(self.index_path))
                if loaded_index.d == self.embedder.dim and loaded_index.ntotal == len(self.workflows):
                    self.index = loaded_index
                    return

            # Rebuild FAISS index from workflows if index missing or dimension changed
            self.rebuild_index()

    def rebuild_index(self) -> None:
        """Rebuilds the FAISS IndexFlatIP from `self.workflows`."""
        self.index = faiss.IndexFlatIP(self.embedder.dim)
        if self.workflows:
            texts = [w.to_embedding_text() for w in self.workflows]
            vecs = self.embedder.embed_texts(texts)
            self.index.add(vecs)
        self.save()

    def save(self) -> None:
        """Persists both the FAISS index and workflow metadata to disk."""
        faiss.write_index(self.index, str(self.index_path))
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump([w.to_dict() for w in self.workflows], f, indent=2, ensure_ascii=False)

    def add_workflow(self, workflow: Workflow, save: bool = True) -> Optional[Workflow]:
        """
        Adds a newly induced workflow (from a succeeded task) into the FAISS index
        and persistent store.

        If `self.dedup_threshold` is set and an existing workflow has cosine
        similarity >= `self.dedup_threshold`, skips adding a duplicate and returns None.
        """
        vec = self.embedder.embed_texts([workflow.to_embedding_text()])

        if self.dedup_threshold is not None and len(self.workflows) > 0:
            scores, indices = self.index.search(vec, 1)
            top_sim = float(scores[0][0])
            top_idx = int(indices[0][0])
            if top_idx >= 0 and top_sim >= self.dedup_threshold:
                dup_id = self.workflows[top_idx].workflow_id
                print(f"  [Dedup] Skipped {workflow.workflow_id} (sim={top_sim:.3f} >= {self.dedup_threshold} with {dup_id})")
                return None

        if workflow.workflow_id in self.workflow_map:
            workflow.workflow_id = self.next_workflow_id()

        self.index.add(vec)
        self.workflows.append(workflow)
        self.workflow_map[workflow.workflow_id] = workflow

        if save:
            self.save()
        return workflow

    def retrieve_knn(
        self,
        question: str,
        categories: Optional[List[str]] = None,
        k: int = 3,
        min_similarity: float = 0.25,
        exclude_case_id: Optional[str] = None,
        gate_localization: bool = False,
    ) -> List[Tuple[Workflow, float]]:
        """
        Retrieves the top-K most relevant workflows for the current task using FAISS KNN.

        Strategy:
        1. Embed the task query (categories + clinical question stem).
        2. Fetch top `min(len, max(k * 5, k + 10))` candidates from FAISS `IndexFlatIP`.
        3. Optionally exclude workflows induced from `exclude_case_id` (prevents same-case leakage).
        4. If `gate_localization=True` and the question is localization-focused (without
           classification/diagnosis), skip workflow injection to avoid spatial anchoring bias.
        5. Apply an optional category Jaccard bonus (`self.category_boost`) so workflows
           matching the same ChestAgentBench reasoning axes rank higher when semantic
           scores are close.
        6. Filter by `min_similarity` and return top-K `(Workflow, score)` pairs.
        """
        if len(self.workflows) == 0 or k <= 0:
            return []

        query_cats = {c.strip().lower() for c in (categories or []) if c.strip()}
        if (
            gate_localization
            and "localization" in query_cats
            and not ({"classification", "diagnosis"} & query_cats)
        ):
            return []

        query_text = build_task_query(question, categories)
        q_vec = self.embedder.embed_query(query_text)

        candidate_k = min(len(self.workflows), max(k * 5, k + 10))
        scores, indices = self.index.search(q_vec, candidate_k)

        excl_case = str(exclude_case_id).strip() if exclude_case_id is not None else ""
        candidates: List[Tuple[Workflow, float]] = []

        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.workflows):
                continue
            sim = float(raw_score)
            if sim < min_similarity:
                continue

            wf = self.workflows[idx]
            if excl_case and str(wf.source_case_id).strip() == excl_case:
                continue
            final_score = sim
            if query_cats and wf.task_categories and self.category_boost > 0:
                wf_cats = {c.strip().lower() for c in wf.task_categories if c.strip()}
                union = query_cats | wf_cats
                if union:
                    jaccard = len(query_cats & wf_cats) / len(union)
                    final_score += self.category_boost * jaccard

            candidates.append((wf, final_score))

        candidates.sort(key=lambda pair: pair[1], reverse=True)
        top_k = candidates[:k]

        for wf, _ in top_k:
            wf.retrieval_count += 1

        return top_k

    def record_outcome(self, retrieved_workflows: List[Tuple[Workflow, float]], is_correct: bool) -> None:
        """Updates `helpful_count` on retrieved workflows when the task succeeds."""
        if not retrieved_workflows:
            return
        if is_correct:
            for wf, _ in retrieved_workflows:
                wf.helpful_count += 1
        self.save()

    def format_retrieved_context(
        self,
        retrieved: List[Tuple[Workflow, float]],
        max_composition_depth: int = 1,
    ) -> str:
        """Formats retrieved KNN workflows (with resolved sub-workflows) for the solver prompt."""
        if not retrieved:
            return ""

        blocks = [
            "=== RETRIEVED RADIOLOGY WORKFLOW MEMORY (from past solved cases) ===",
            "Use these proven workflows as procedural guidance. Adapt them to the current radiograph(s) and verify all findings directly.",
        ]
        for wf, score in retrieved:
            blocks.append(
                wf.format_for_prompt(
                    workflow_lookup=self.workflow_map,
                    similarity_score=score,
                    max_depth=max_composition_depth,
                )
            )
        blocks.append("=== END OF RETRIEVED WORKFLOW MEMORY ===")
        return "\n\n".join(blocks)
