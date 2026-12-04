"""
Workflow Data Schema & Compositional Workflow Resolution
--------------------------------------------------------
Defines the structured representation of a radiology reasoning workflow
stored in the FAISS-backed Workflow Memory.

Supports **compositional workflows**: a workflow `W_k` can reference
prerequisite or sub-workflows via `sub_workflows: ["W1", "W3"]`, allowing
hierarchical reuse of proven radiology reasoning patterns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Optional, Dict, Any


@dataclass
class WorkflowStep:
    """A single actionable step inside a radiology workflow."""
    step_number: int
    action: str
    tool: Optional[str] = None  # e.g., "chest_xray_classifier", "chest_xray_segmentation", "visual_inspection"
    rationale: str = ""
    expected_output: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowStep":
        return cls(
            step_number=int(data.get("step_number", 1)),
            action=str(data.get("action", "")).strip(),
            tool=data.get("tool"),
            rationale=str(data.get("rationale", "")).strip(),
            expected_output=str(data.get("expected_output", "")).strip(),
        )


@dataclass
class Workflow:
    """
    A reusable, generalizable radiology problem-solving workflow.

    Attributes:
        workflow_id: Unique ID, e.g. "W1", "W2", ...
        title: Short descriptive name of the clinical/reasoning pattern.
        task_categories: ChestAgentBench axes (e.g., ["localization", "comparison"]).
        trigger_description: Natural-language description of *when* to apply this
            workflow (used as the primary text for embedding & FAISS KNN retrieval).
        sub_workflows: List of existing workflow IDs composed/referenced by this workflow.
        steps: Ordered sequence of clinical/tool steps.
        key_insights: Generalizable diagnostic rules or cross-check heuristics.
        pitfalls_avoided: Common errors or tool false-positives to watch out for.
        source_question_id: Question ID from which this workflow was induced.
        source_case_id: Case ID from which this workflow was induced.
        tools_used: MedRAX tools involved in the successful trace.
        created_at: ISO timestamp.
        retrieval_count: Number of times this workflow was retrieved via KNN.
        helpful_count: Number of retrieved tasks that succeeded when this workflow was in context.
    """
    workflow_id: str
    title: str
    task_categories: List[str]
    trigger_description: str
    steps: List[WorkflowStep]
    sub_workflows: List[str] = field(default_factory=list)
    key_insights: List[str] = field(default_factory=list)
    pitfalls_avoided: List[str] = field(default_factory=list)
    source_question_id: str = ""
    source_case_id: str = ""
    tools_used: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    retrieval_count: int = 0
    helpful_count: int = 0

    def to_embedding_text(self) -> str:
        """
        Constructs the canonical text representation embedded into FAISS.
        Emphasizes task categories, trigger conditions, tools, and step actions
        so KNN matches structural task similarity rather than patient-specific trivia.
        """
        cats = ", ".join(self.task_categories) if self.task_categories else "general"
        tools = ", ".join(self.tools_used) if self.tools_used else "direct_vision"
        step_summary = " -> ".join(
            f"[{s.tool or 'reason'}] {s.action}" for s in self.steps[:6]
        )
        return (
            f"Categories: {cats} | Title: {self.title} | "
            f"When to apply: {self.trigger_description} | "
            f"Tools: {tools} | Steps: {step_summary}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Workflow":
        raw_steps = data.get("steps", [])
        steps = [
            s if isinstance(s, WorkflowStep) else WorkflowStep.from_dict(s)
            for s in raw_steps
        ]
        return cls(
            workflow_id=str(data["workflow_id"]),
            title=str(data.get("title", "Untitled Workflow")),
            task_categories=list(data.get("task_categories", [])),
            trigger_description=str(data.get("trigger_description", "")),
            steps=steps,
            sub_workflows=list(data.get("sub_workflows", [])),
            key_insights=list(data.get("key_insights", [])),
            pitfalls_avoided=list(data.get("pitfalls_avoided", [])),
            source_question_id=str(data.get("source_question_id", "")),
            source_case_id=str(data.get("source_case_id", "")),
            tools_used=list(data.get("tools_used", [])),
            created_at=str(data.get("created_at", datetime.utcnow().isoformat())),
            retrieval_count=int(data.get("retrieval_count", 0)),
            helpful_count=int(data.get("helpful_count", 0)),
        )

    def format_for_prompt(
        self,
        workflow_lookup: Optional[Dict[str, "Workflow"]] = None,
        similarity_score: Optional[float] = None,
        max_depth: int = 1,
        _visited: Optional[set] = None,
    ) -> str:
        """
        Formats this workflow (and recursively resolves `sub_workflows` up to `max_depth`)
        into a clean, token-efficient prompt block for the solver agent.
        """
        if _visited is None:
            _visited = set()
        _visited.add(self.workflow_id)

        score_str = f" (similarity: {similarity_score:.3f})" if similarity_score is not None else ""
        cats_str = ", ".join(self.task_categories) if self.task_categories else "general"
        lines = [
            f"### Workflow {self.workflow_id}: {self.title}{score_str}",
            f"- **Categories**: {cats_str}",
            f"- **When to use**: {self.trigger_description}",
        ]
        if self.sub_workflows:
            lines.append(f"- **Composes Sub-Workflows**: {', '.join(self.sub_workflows)}")

        lines.append("- **Steps**:")
        for s in self.steps:
            tool_tag = f"[{s.tool}] " if s.tool else ""
            lines.append(f"  {s.step_number}. {tool_tag}{s.action}")
            if s.rationale:
                lines.append(f"     - *Why*: {s.rationale}")

        if self.key_insights:
            lines.append("- **Key Insights**: " + "; ".join(self.key_insights))
        if self.pitfalls_avoided:
            lines.append("- **Pitfalls to Avoid**: " + "; ".join(self.pitfalls_avoided))

        # Recursively include referenced sub-workflows (cycle-safe, depth-bounded)
        if workflow_lookup and self.sub_workflows and max_depth > 0:
            for sub_id in self.sub_workflows:
                if sub_id in _visited:
                    continue
                sub_wf = workflow_lookup.get(sub_id)
                if sub_wf is not None:
                    lines.append(f"\n  > **Referenced Sub-Workflow {sub_id} ({sub_wf.title})**:")
                    for sub_step in sub_wf.steps:
                        t_tag = f"[{sub_step.tool}] " if sub_step.tool else ""
                        lines.append(f"  > {sub_step.step_number}. {t_tag}{sub_step.action}")
                    _visited.add(sub_id)

        return "\n".join(lines)
