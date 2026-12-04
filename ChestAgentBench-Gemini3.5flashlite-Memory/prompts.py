"""
Prompts for ChestAgentBench Workflow Induction & Memory-Augmented Solving
------------------------------------------------------------------------
Contains:
1. `WORKFLOW_INDUCTION_SYSTEM_PROMPT` & `build_workflow_induction_prompt(...)`:
   Instructs Gemini 3.5 Flash Lite to distill a **generalizable, compositional**
   radiology workflow from a *succeeded* task trajectory.
2. `build_memory_augmented_instruction(...)`:
   Injects KNN-retrieved workflows into the ChestAgentBench solver prompt.
"""

from typing import List, Optional, Tuple
from workflow_schema import Workflow


WORKFLOW_INDUCTION_SYSTEM_PROMPT = """You are an expert thoracic radiologist and AI workflow architect.
Your job is to distill a **reusable, generalizable, compositional clinical reasoning workflow** from a radiology question-answering trajectory that **succeeded** (answered correctly).

Rules for Workflow Induction:
1. **Generalize, Do Not Memorize**: Never include case-specific file paths, patient ages/IDs unless clinically prototypical, exact bounding-box coordinates, or the specific multiple-choice letter (A-F) as a rule. Extract the *repeatable procedure* that transfers to unseen chest X-ray cases of the same type.
2. **Tool-Aware Steps**: When the trajectory used MedRAX tools (e.g., `chest_xray_classifier`, `chest_xray_segmentation`, `chest_xray_report_generator`, `chest_xray_expert`, `llava_med_qa`, `xray_phrase_grounding`, or `visual_inspection`), specify *which* tool to use, *why*, and *how* to cross-check its output against direct visual inspection (since automated tools can have false positives or misses).
3. **Compositional Workflows**: You will be shown any existing workflows (`W1`, `W2`, ...) that were retrieved before solving this task. If the new workflow builds upon, extends, or combines one or more of them, reference their IDs in `"sub_workflows"` (e.g. `["W1"]`) and focus `"steps"` on the new orchestration or specialized refinement. If it is a standalone pattern, set `"sub_workflows": []`.
4. **Concise & Actionable**: Keep steps clear, ordered (3 to 6 steps), and focused on clinical discrimination (e.g., how to distinguish competing differential diagnoses or localize findings).
5. **Strict JSON Output**: Return ONLY valid JSON matching the schema below, with no markdown fences or extra commentary."""


def build_workflow_induction_prompt(
    workflow_id: str,
    question: str,
    categories: List[str],
    tools_called: List[str],
    agent_reasoning: str,
    gold_answer: str,
    retrieved_workflows: Optional[List[Tuple[Workflow, float]]] = None,
) -> str:
    """
    Builds the user prompt for Gemini 3.5 Flash Lite to induce a new workflow
    after a task is solved correctly.
    """
    cats_str = ", ".join(categories) if categories else "general"
    tools_str = ", ".join(tools_called) if tools_called else "none (direct visual reasoning)"

    if retrieved_workflows:
        ret_lines = []
        for wf, score in retrieved_workflows:
            ret_lines.append(
                f"- {wf.workflow_id} ({wf.title}, sim={score:.3f}): {wf.trigger_description}"
            )
        retrieved_block = "\n".join(ret_lines)
    else:
        retrieved_block = "None (memory was empty or no similar workflow was retrieved)."

    # Truncate very long reasoning traces to keep prompt token-efficient
    reasoning_excerpt = (agent_reasoning or "").strip()
    if len(reasoning_excerpt) > 3000:
        reasoning_excerpt = reasoning_excerpt[:3000] + "\n...[truncated]..."

    return f"""A ChestAgentBench task was just solved **CORRECTLY**. Induce a new reusable workflow `{workflow_id}`.

### Task Metadata
- **Categories / Reasoning Axes**: {cats_str}
- **Tools Called**: {tools_str}
- **Correct Answer Letter**: {gold_answer} (for your verification only — DO NOT hardcode this letter in the workflow)

### Existing Workflows Retrieved Before Solving
{retrieved_block}

### Clinical Question
{question}

### Successful Agent Reasoning Trace
{reasoning_excerpt}

### Required JSON Schema
Output ONLY a single JSON object with this exact structure:
{{
  "workflow_id": "{workflow_id}",
  "title": "Short descriptive title of the clinical/reasoning pattern",
  "task_categories": {categories},
  "trigger_description": "1-2 sentences describing WHEN to retrieve and apply this workflow (clinical question type, anatomical/diagnostic pattern).",
  "sub_workflows": [],
  "steps": [
    {{
      "step_number": 1,
      "action": "Clear imperative instruction for this step",
      "tool": "tool_name_or_null (e.g. chest_xray_classifier, chest_xray_segmentation, chest_xray_expert, chest_xray_report_generator, xray_phrase_grounding, visual_inspection, or null)",
      "rationale": "Why this step matters for accuracy",
      "expected_output": "What finding or signal to look for"
    }}
  ],
  "key_insights": [
    "Generalizable diagnostic rule or cross-check heuristic"
  ],
  "pitfalls_avoided": [
    "Common misinterpretation or tool limitation to watch out for"
  ]
}}"""


def build_memory_augmented_instruction(
    base_instruction: str,
    retrieved_memory_text: str,
) -> str:
    """
    Prepends retrieved KNN workflow memory to the agent's task instruction.
    If no workflows were retrieved (e.g., Task 1), returns `base_instruction` unchanged.
    """
    if not retrieved_memory_text or not retrieved_memory_text.strip():
        return base_instruction
    return f"{retrieved_memory_text}\n\n{base_instruction}"
