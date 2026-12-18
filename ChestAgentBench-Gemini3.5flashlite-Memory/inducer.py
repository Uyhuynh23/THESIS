"""
Workflow Inducer (Gemini 3.5 Flash Lite)
----------------------------------------
Calls Gemini 3.5 Flash Lite ONLY when a task succeeds (`is_correct == True`)
to induce a structured, generalizable, compositional `Workflow` object.
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Optional, Tuple, Dict, Any

from prompts import WORKFLOW_INDUCTION_SYSTEM_PROMPT, build_workflow_induction_prompt
from workflow_schema import Workflow, WorkflowStep


def extract_genai_response_text(resp: Any) -> str:
    """
    Safely extracts text from Vertex AI or Google AI Studio responses,
    joining multi-part candidates where `resp.text` raises
    `ValueError: Multiple content parts are not supported.`
    """
    candidates = getattr(resp, "candidates", None)
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        texts = [str(getattr(p, "text", "")) for p in parts if getattr(p, "text", None)]
        if texts:
            return "".join(texts)
    return str(getattr(resp, "text", "") or "")


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Robustly extracts a JSON object from LLM output (handles accidental markdown fences)."""
    cleaned = text.strip()
    # Strip ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class WorkflowInducer:
    """
    Uses Gemini (default: `gemini-3.5-flash-lite`) to distill a succeeded
    task trajectory into a `Workflow` for the FAISS memory store.
    """

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        provider: str = "gemini",
        vertex_project: Optional[str] = None,
        vertex_location: str = "us-central1",
    ):
        self.model_name = model_name
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or ""
        ).split(",")[0].strip()
        self.temperature = temperature
        self.provider = provider.strip().lower()
        self.vertex_project = vertex_project or os.getenv("GOOGLE_CLOUD_PROJECT")
        self.vertex_location = vertex_location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

    def _call_gemini(self, prompt: str) -> str:
        if self.provider == "vertexai":
            from google import genai
            from google.genai import types

            client = genai.Client(
                vertexai=True,
                project=self.vertex_project,
                location=self.vertex_location,
            )
            resp = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=WORKFLOW_INDUCTION_SYSTEM_PROMPT,
                    temperature=self.temperature,
                    response_mime_type="application/json",
                ),
            )
            return extract_genai_response_text(resp)

        import google.generativeai as genai

        if not self.api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY is required when provider='gemini'.")
        genai.configure(api_key=self.api_key)

        model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=WORKFLOW_INDUCTION_SYSTEM_PROMPT,
            generation_config={
                "temperature": self.temperature,
                "response_mime_type": "application/json",
            },
        )
        resp = model.generate_content(prompt)
        return extract_genai_response_text(resp)

    def induce_workflow(
        self,
        workflow_id: str,
        question: str,
        categories: List[str],
        tools_called: List[str],
        agent_reasoning: str,
        gold_answer: str,
        question_id: str = "",
        case_id: str = "",
        retrieved_workflows: Optional[List[Tuple[Workflow, float]]] = None,
        rate_limit_fn=None,
        allow_fallback: bool = True,
    ) -> Optional[Workflow]:
        """
        Induces a new `Workflow` from a succeeded task.
        Falls back to a deterministic heuristic workflow if JSON parsing fails,
        so a succeeded task never crashes the evaluation loop.
        """
        prompt = build_workflow_induction_prompt(
            workflow_id=workflow_id,
            question=question,
            categories=categories,
            tools_called=tools_called,
            agent_reasoning=agent_reasoning,
            gold_answer=gold_answer,
            retrieved_workflows=retrieved_workflows,
        )

        if rate_limit_fn is not None:
            rate_limit_fn()

        try:
            raw_text = self._call_gemini(prompt)
            data = _extract_json_block(raw_text)
            data["workflow_id"] = workflow_id
            data["source_question_id"] = question_id
            data["source_case_id"] = case_id
            data["tools_used"] = list(tools_called)
            if not data.get("task_categories"):
                data["task_categories"] = list(categories)

            # Validate sub_workflows only reference IDs that were actually in retrieved context
            valid_retrieved_ids = {wf.workflow_id for wf, _ in (retrieved_workflows or [])}
            raw_subs = data.get("sub_workflows") or []
            data["sub_workflows"] = [s for s in raw_subs if s in valid_retrieved_ids]

            return Workflow.from_dict(data)
        except Exception as e:
            err_str = str(e).lower()
            if any(k in err_str for k in ["429", "quota", "resource_exhausted", "rate limit", "too many requests"]):
                raise
            if not allow_fallback:
                print(f"[Warning] Skipping workflow {workflow_id} (--no-fallback) due to: {e}")
                return None
            print(f"[Warning] Workflow induction fallback for {workflow_id} due to: {e}")
            return self._fallback_workflow(
                workflow_id=workflow_id,
                question=question,
                categories=categories,
                tools_called=tools_called,
                question_id=question_id,
                case_id=case_id,
                retrieved_workflows=retrieved_workflows,
            )

    @staticmethod
    def _fallback_workflow(
        workflow_id: str,
        question: str,
        categories: List[str],
        tools_called: List[str],
        question_id: str,
        case_id: str,
        retrieved_workflows: Optional[List[Tuple[Workflow, float]]] = None,
    ) -> Workflow:
        steps = []
        for idx, t in enumerate(tools_called or ["visual_inspection"], start=1):
            steps.append(
                WorkflowStep(
                    step_number=idx,
                    action=f"Run {t} and cross-check findings against the radiograph.",
                    tool=t,
                    rationale="Verify automated evidence before selecting an option.",
                )
            )
        steps.append(
            WorkflowStep(
                step_number=len(steps) + 1,
                action="Synthesize tool outputs with visual inspection and eliminate inconsistent options.",
                tool=None,
                rationale="Ensure final answer aligns with all clinical evidence.",
            )
        )
        return Workflow(
            workflow_id=workflow_id,
            title=f"Radiology Workflow ({', '.join(categories) or 'general'})",
            task_categories=list(categories),
            trigger_description=question.splitlines()[0][:200],
            steps=steps,
            sub_workflows=[wf.workflow_id for wf, _ in (retrieved_workflows or [])[:1]],
            source_question_id=question_id,
            source_case_id=case_id,
            tools_used=list(tools_called),
        )
