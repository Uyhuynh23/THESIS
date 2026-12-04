"""
Hindsight Reflective & Compacted Memory + Tool-Governance Store (V3-A & V3-B)
------------------------------------------------------------------------------
Implements:
1. `BeliefRule`: Confidence-weighted procedural & failure-pitfall rules.
2. `HindsightMemoryStore`:
   - Learns from BOTH failures (Failure Reflection -> Pitfall Rules) and
     successes (Procedural Rules).
   - Category-gated retrieval: suppresses location-biased procedural rules on
     pure `localization` questions (fixing V2's -4.9 pp regression).
   - Periodic Compaction (every `compact_every` questions): utility pruning
     + confidence decay + capacity cap (`max_rules`) with FAISS index rebuild.
3. `ToolGovernanceStore` (for V3-B):
   - Hindsight Entity Profile for each MedRAX tool per reasoning category
     (`TRUSTED`, `CAUTION`, `AVOID`) updated from task outcomes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from embedder import BaseEmbedder
from inducer import _extract_json_block, extract_genai_response_text
from memory_store import build_task_query


HINDSIGHT_REFLECT_SYSTEM_PROMPT = """You are an expert thoracic radiologist and cognitive memory architect.
Distill a single, concise, disease-agnostic clinical rule from a chest X-ray reasoning trajectory.

Rules:
1. **Never memorize** case IDs, file paths, specific patient demographics, rare disease names, or answer letters (A-F).
2. If the trajectory **FAILED**, diagnose *why* the reasoning went wrong (e.g., anchored on fever without checking rib/pleural clues, confused left/right laterality, skipped costophrenic angles) and write a **Pitfall / Check Rule** (1-2 sentences).
3. If the trajectory **SUCCEEDED**, extract a **transferable clinical discrimination heuristic** (1-2 sentences) — avoid baking in a specific lung lobe unless it is a general anatomical check (e.g., "Check both costophrenic angles").
4. Output ONLY valid JSON with no markdown fences."""


@dataclass
class BeliefRule:
    """A confidence-weighted Hindsight rule (procedural or failure-pitfall)."""
    rule_id: str
    rule_type: str  # "pitfall" or "procedural"
    title: str
    trigger_description: str
    instruction: str
    task_categories: List[str] = field(default_factory=list)
    source_case_id: str = ""
    confidence: float = 0.65
    retrieval_count: int = 0
    helpful_count: int = 0
    harmful_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_embedding_text(self) -> str:
        cats = ", ".join(self.task_categories) if self.task_categories else "general"
        return (
            f"Type: {self.rule_type} | Categories: {cats} | "
            f"Title: {self.title} | When: {self.trigger_description} | Rule: {self.instruction}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BeliefRule":
        return cls(
            rule_id=str(data["rule_id"]),
            rule_type=str(data.get("rule_type", "procedural")),
            title=str(data.get("title", "Clinical Rule")),
            trigger_description=str(data.get("trigger_description", "")),
            instruction=str(data.get("instruction", "")),
            task_categories=list(data.get("task_categories", [])),
            source_case_id=str(data.get("source_case_id", "")),
            confidence=float(data.get("confidence", 0.65)),
            retrieval_count=int(data.get("retrieval_count", 0)),
            helpful_count=int(data.get("helpful_count", 0)),
            harmful_count=int(data.get("harmful_count", 0)),
            created_at=str(data.get("created_at", datetime.utcnow().isoformat())),
        )


class HindsightMemoryStore:
    """FAISS-backed Hindsight Belief/Pitfall store with periodic compaction."""

    def __init__(
        self,
        memory_dir: str | Path,
        embedder: BaseEmbedder,
        dedup_threshold: float = 0.85,
        max_rules: int = 60,
        min_utility_retrievals: int = 3,
        min_utility_rate: float = 0.45,
    ):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.dedup_threshold = dedup_threshold
        self.max_rules = max_rules
        self.min_utility_retrievals = min_utility_retrievals
        self.min_utility_rate = min_utility_rate

        self.index_path = self.memory_dir / "hindsight_faiss.index"
        self.store_path = self.memory_dir / "hindsight_rules.json"

        self.rules: List[BeliefRule] = []
        self.rule_map: Dict[str, BeliefRule] = {}
        self.next_seq_id: int = 1
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.embedder.dim)
        self._load_if_exists()

    def __len__(self) -> int:
        return len(self.rules)

    def _load_if_exists(self) -> None:
        if self.store_path.exists():
            with open(self.store_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, dict):
                raw_rules = payload.get("rules", [])
                self.next_seq_id = int(payload.get("next_seq_id", len(raw_rules) + 1))
            else:
                raw_rules = payload
                self.next_seq_id = len(raw_rules) + 1
            self.rules = [BeliefRule.from_dict(r) for r in raw_rules]
            self.rule_map = {r.rule_id: r for r in self.rules}
            self.rebuild_index()

    def rebuild_index(self) -> None:
        self.index = faiss.IndexFlatIP(self.embedder.dim)
        if self.rules:
            vecs = self.embedder.embed_texts([r.to_embedding_text() for r in self.rules])
            self.index.add(vecs)
        self.save()

    def save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(
                {"next_seq_id": self.next_seq_id, "rules": [r.to_dict() for r in self.rules]},
                f,
                indent=2,
                ensure_ascii=False,
            )

    def add_rule(self, rule: BeliefRule, save: bool = True) -> Optional[BeliefRule]:
        vec = self.embedder.embed_texts([rule.to_embedding_text()])
        if len(self.rules) > 0 and self.dedup_threshold is not None:
            scores, indices = self.index.search(vec, 1)
            top_sim = float(scores[0][0])
            top_idx = int(indices[0][0])
            if top_idx >= 0 and top_sim >= self.dedup_threshold:
                existing = self.rules[top_idx]
                existing.confidence = min(0.95, existing.confidence + 0.05)
                if save:
                    self.save()
                print(f"  [Hindsight Dedup] Reinforced {existing.rule_id} (sim={top_sim:.3f})")
                return None

        rule.rule_id = f"H{self.next_seq_id}"
        self.next_seq_id += 1
        self.index.add(vec)
        self.rules.append(rule)
        self.rule_map[rule.rule_id] = rule
        if save:
            self.save()
        return rule

    def retrieve_for_task(
        self,
        question: str,
        categories: Optional[List[str]] = None,
        k: int = 3,
        min_similarity: float = 0.55,
        exclude_case_id: Optional[str] = None,
        gate_localization: bool = True,
    ) -> List[Tuple[BeliefRule, float]]:
        """
        Category-gated, confidence-weighted KNN retrieval:
        - Excludes same-case rules (`exclude_case_id`).
        - When `gate_localization=True` and the task is `localization`-focused
          (without `classification`/`diagnosis`), skips `procedural` rules to
          prevent spatial/lobe anchoring bias, allowing only `pitfall` checks.
        """
        if len(self.rules) == 0 or k <= 0:
            return []

        cats_lower = {c.strip().lower() for c in (categories or []) if c.strip()}
        is_pure_loc = (
            gate_localization
            and "localization" in cats_lower
            and not ({"classification", "diagnosis"} & cats_lower)
        )

        q_vec = self.embedder.embed_query(build_task_query(question, categories))
        cand_k = min(len(self.rules), max(k * 6, k + 15))
        scores, indices = self.index.search(q_vec, cand_k)

        excl = str(exclude_case_id).strip() if exclude_case_id is not None else ""
        candidates: List[Tuple[BeliefRule, float]] = []

        for raw_sim, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.rules):
                continue
            sim = float(raw_sim)
            if sim < min_similarity:
                continue
            rule = self.rules[idx]
            if excl and str(rule.source_case_id).strip() == excl:
                continue
            if is_pure_loc and rule.rule_type == "procedural":
                continue

            composite = 0.70 * sim + 0.30 * rule.confidence
            candidates.append((rule, composite))

        candidates.sort(key=lambda pair: pair[1], reverse=True)
        top_k = candidates[:k]
        for r, _ in top_k:
            r.retrieval_count += 1
        return top_k

    def record_outcome(self, retrieved: List[Tuple[BeliefRule, float]], is_correct: bool) -> None:
        if not retrieved:
            return
        for rule, _ in retrieved:
            if is_correct:
                rule.helpful_count += 1
                rule.confidence = min(0.95, rule.confidence + 0.06)
            else:
                rule.harmful_count += 1
                rule.confidence = max(0.10, rule.confidence - 0.10)
        self.save()

    def compact_memory(self) -> Dict[str, int]:
        """
        Periodic Compaction Phase:
        1. Prune rules with retrieval_count >= min_utility_retrievals and low helpful rate or low confidence.
        2. Enforce `max_rules` cap by keeping highest utility * confidence rules.
        3. Rebuild FAISS index cleanly.
        """
        before = len(self.rules)
        if before == 0:
            return {"before": 0, "after": 0, "pruned": 0}

        kept: List[BeliefRule] = []
        for r in self.rules:
            if r.retrieval_count >= self.min_utility_retrievals:
                rate = r.helpful_count / max(1, r.retrieval_count)
                if rate < self.min_utility_rate or r.confidence < 0.35:
                    continue
            kept.append(r)

        if len(kept) > self.max_rules:
            kept.sort(
                key=lambda r: (
                    r.confidence * ((r.helpful_count + 1.0) / (r.retrieval_count + 2.0)),
                    r.helpful_count,
                ),
                reverse=True,
            )
            kept = kept[: self.max_rules]

        self.rules = kept
        self.rule_map = {r.rule_id: r for r in self.rules}
        self.rebuild_index()
        after = len(self.rules)
        pruned = before - after
        print(f"  [Compaction] Hindsight memory compacted: {before} -> {after} rules (pruned {pruned})")
        return {"before": before, "after": after, "pruned": pruned}

    @staticmethod
    def format_retrieved_context(retrieved: List[Tuple[BeliefRule, float]]) -> str:
        if not retrieved:
            return ""
        lines = [
            "=== HINDSIGHT CLINICAL MEMORY (Confidence-Weighted Rules & Pitfalls) ===",
            "Apply relevant checks below; always verify directly against the radiograph(s).",
        ]
        for r, score in retrieved:
            tag = "PITFALL CHECK" if r.rule_type == "pitfall" else "HEURISTIC"
            lines.append(
                f"- [{tag} | {r.rule_id} | conf={r.confidence:.2f} | score={score:.2f}] "
                f"**{r.title}**: {r.instruction}"
            )
        lines.append("=== END OF HINDSIGHT MEMORY ===")
        return "\n".join(lines)


class HindsightReflector:
    """Generates `BeliefRule`s from BOTH failures (pitfalls) and successes (heuristics)."""

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        provider: str = "gemini",
        api_key: Optional[str] = None,
        vertex_project: Optional[str] = None,
        vertex_location: str = "us-central1",
        temperature: float = 0.2,
    ):
        self.model_name = model_name
        self.provider = provider.strip().lower()
        self.api_key = (
            api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).split(",")[0].strip()
        self.vertex_project = vertex_project or os.getenv("GOOGLE_CLOUD_PROJECT")
        self.vertex_location = vertex_location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        self.temperature = temperature

    def _call_llm(self, prompt: str) -> str:
        if self.provider == "vertexai":
            import vertexai
            from vertexai.generative_models import GenerativeModel, GenerationConfig

            vertexai.init(project=self.vertex_project, location=self.vertex_location)
            model = GenerativeModel(
                model_name=self.model_name,
                system_instruction=HINDSIGHT_REFLECT_SYSTEM_PROMPT,
            )
            resp = model.generate_content(
                prompt,
                generation_config=GenerationConfig(
                    temperature=self.temperature,
                    response_mime_type="application/json",
                ),
            )
            return extract_genai_response_text(resp)

        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=HINDSIGHT_REFLECT_SYSTEM_PROMPT,
            generation_config={"temperature": self.temperature, "response_mime_type": "application/json"},
        )
        resp = model.generate_content(prompt)
        return extract_genai_response_text(resp)

    def reflect(
        self,
        question: str,
        categories: List[str],
        prediction: Optional[str],
        gold_answer: str,
        is_correct: bool,
        reasoning: str,
        case_id: str = "",
        rate_limit_fn=None,
    ) -> Optional[BeliefRule]:
        outcome_str = "SUCCEEDED" if is_correct else f"FAILED (predicted={prediction}, gold={gold_answer})"
        rule_type = "procedural" if is_correct else "pitfall"
        excerpt = (reasoning or "").strip()[:2000]

        prompt = (
            f"A ChestAgentBench question just **{outcome_str}**.\n"
            f"Categories: {', '.join(categories) or 'general'}\n\n"
            f"Question:\n{question}\n\n"
            f"Model Reasoning:\n{excerpt}\n\n"
            f"Output ONLY JSON:\n"
            f'{{\n'
            f'  "rule_type": "{rule_type}",\n'
            f'  "title": "Short disease-agnostic title (4-8 words)",\n'
            f'  "trigger_description": "1 sentence describing when this rule applies",\n'
            f'  "instruction": "1-2 concise actionable sentences (no case IDs, no A-F letters)"\n'
            f'}}'
        )
        if rate_limit_fn is not None:
            rate_limit_fn()

        try:
            raw = self._call_llm(prompt)
            data = _extract_json_block(raw)
            return BeliefRule(
                rule_id="H_TMP",
                rule_type=rule_type,
                title=str(data.get("title", "Clinical Rule")).strip(),
                trigger_description=str(data.get("trigger_description", "")).strip(),
                instruction=str(data.get("instruction", "")).strip(),
                task_categories=list(categories),
                source_case_id=str(case_id),
                confidence=0.70 if not is_correct else 0.65,
            )
        except Exception as e:
            err_str = str(e).lower()
            if any(k in err_str for k in ["429", "quota", "resource_exhausted", "rate limit", "too many requests"]):
                raise
            print(f"  [Warning] Hindsight reflection skipped due to: {e}")
            return None


class ToolGovernanceStore:
    """
    Hindsight Entity Profile for MedRAX tools (V3-B).
    Tracks per-tool, per-category helpful/harmful counts and emits
    TRUSTED / CAUTION / AVOID guidance in the agent prompt.
    """

    def __init__(self, store_path: str | Path, tool_names: Optional[List[str]] = None):
        self.store_path = Path(store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        # stats[tool_name][category] = {"helpful": int, "harmful": int, "total": int}
        self.stats: Dict[str, Dict[str, Dict[str, int]]] = {}
        self.default_tools = tool_names or [
            "chest_xray_classifier",
            "chest_xray_segmentation",
            "chest_xray_report_generator",
            "chest_xray_expert",
        ]
        if self.store_path.exists():
            with open(self.store_path, "r", encoding="utf-8") as f:
                self.stats = json.load(f)

    def save(self) -> None:
        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(self.stats, f, indent=2)

    def _get_trust_label(self, helpful: int, harmful: int, total: int) -> str:
        if total < 4:
            return "CAUTION (explore)"
        rate = helpful / max(1, total)
        harm_rate = harmful / max(1, total)
        if rate >= 0.65 and harm_rate <= 0.30:
            return "TRUSTED"
        if harm_rate >= 0.50:
            return "AVOID"
        return "CAUTION"

    def record_tool_outcome(self, tools_called: List[str], categories: List[str], is_correct: bool) -> None:
        cats = [c.strip().lower() for c in categories if c.strip()] or ["general"]
        for t in set(tools_called or []):
            t_dict = self.stats.setdefault(t, {})
            for c in cats:
                c_dict = t_dict.setdefault(c, {"helpful": 0, "harmful": 0, "total": 0})
                c_dict["total"] += 1
                if is_correct:
                    c_dict["helpful"] += 1
                else:
                    c_dict["harmful"] += 1
        self.save()

    def format_governance_prompt(self, categories: List[str]) -> str:
        if not self.stats:
            return (
                "=== TOOL GOVERNANCE ===\n"
                "All MedRAX tools are currently uncalibrated (CAUTION). Only invoke a tool if you need "
                "quantitative measurements or targeted confirmation, and verify outputs visually.\n"
                "=== END TOOL GOVERNANCE ==="
            )
        cats = [c.strip().lower() for c in categories if c.strip()] or ["general"]
        lines = ["=== HINDSIGHT TOOL GOVERNANCE (Learned Per-Category Reliability) ==="]
        for tool_name, cat_map in sorted(self.stats.items()):
            h_sum = sum(cat_map.get(c, {}).get("helpful", 0) for c in cats)
            bad_sum = sum(cat_map.get(c, {}).get("harmful", 0) for c in cats)
            tot_sum = sum(cat_map.get(c, {}).get("total", 0) for c in cats)
            label = self._get_trust_label(h_sum, bad_sum, tot_sum)
            lines.append(f"- `{tool_name}`: **{label}** (helpful={h_sum}/{tot_sum} on [{', '.join(cats)}])")
        lines.append("Prefer TRUSTED tools; skip AVOID tools and rely on direct visual inspection instead.")
        lines.append("=== END TOOL GOVERNANCE ===")
        return "\n".join(lines)
