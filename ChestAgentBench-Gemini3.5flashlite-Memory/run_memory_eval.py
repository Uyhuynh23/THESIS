"""
ChestAgentBench Online Evaluation with FAISS Workflow Memory (Gemini 3.5 Flash Lite)
-----------------------------------------------------------------------------------
Implements the online solve -> evaluate -> induce-on-success loop:
  Task t:
    1. Retrieve top-K similar workflows from FAISS (if memory non-empty).
    2. Solve Task t with retrieved workflows injected into the prompt.
    3. Evaluate prediction against gold_answer.
    4. If CORRECT: induce a new (possibly compositional) workflow W_k and add to FAISS.
       If INCORRECT: do NOT add a workflow (memory unchanged).

Reuses MedRAX agent & evaluation utilities from `../MedRAX-ChestAgentBench`.
"""

from __future__ import annotations

import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Dict, Any, List, Optional, Tuple

MEMORY_ROOT = Path(__file__).resolve().parent
DEFAULT_MEDRAX_ROOT = MEMORY_ROOT.parent / "MedRAX-ChestAgentBench"

from embedder import create_embedder
from memory_store import FAISSWorkflowMemory
from prompts import build_memory_augmented_instruction
from inducer import WorkflowInducer, extract_genai_response_text
from workflow_schema import Workflow
from hindsight_memory import HindsightMemoryStore, HindsightReflector, ToolGovernanceStore


def _attach_medrax_path(medrax_root: Path) -> None:
    if str(medrax_root) not in sys.path:
        sys.path.insert(0, str(medrax_root))


def evaluate_baseline_gemini_with_memory(
    example: Dict[str, Any],
    figures_dir: Path,
    memory_context: str,
    model_name: str = "gemini-3.5-flash-lite",
    api_key: Optional[str] = None,
    provider: str = "gemini",
    vertex_project: Optional[str] = None,
    vertex_location: str = "us-central1",
) -> Dict[str, Any]:
    """Direct Gemini 3.5 Flash Lite evaluation (AI Studio or Vertex AI) augmented with retrieved KNN workflows."""
    from PIL import Image
    from scripts.run_evaluation import (
        extract_answer_letter,
        wait_for_gemini_rate_limit,
        DailyQuotaExhaustedError,
    )

    base_prompt = (
        f"You are an expert thoracic radiologist.\n"
        f"Given the clinical case and thoracic radiographs, answer this multiple choice question.\n\n"
        f"{example['question']}\n\n"
        f"Analyze the imaging carefully. State your reasoning, then conclude with 'Answer: X' (where X is A, B, C, D, E, or F)."
    )
    prompt = build_memory_augmented_instruction(base_prompt, memory_context)
    parts: List[Any] = [prompt]

    image_paths = example.get("images", [])
    if isinstance(image_paths, str):
        image_paths = [image_paths]

    loaded_pil_images = []
    for img_rel in image_paths:
        clean = img_rel.replace("figures/", "") if img_rel.startswith("figures/") else img_rel
        full_img_path = figures_dir / clean
        if full_img_path.exists():
            try:
                loaded_pil_images.append(Image.open(full_img_path).convert("RGB"))
            except Exception as e:
                print(f"[Warning] Failed to load image {full_img_path}: {e}")

    try:
        if provider == "vertexai":
            import io
            from google import genai
            from google.genai import types

            client = genai.Client(
                vertexai=True,
                project=vertex_project or os.getenv("GOOGLE_CLOUD_PROJECT"),
                location=vertex_location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
            )
            for img in loaded_pil_images:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=90)
                parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
            resp = client.models.generate_content(model=model_name, contents=parts)
            raw_response = extract_genai_response_text(resp)
        else:
            import google.generativeai as genai

            active_key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").split(",")[0].strip()
            genai.configure(api_key=active_key)
            parts.extend(loaded_pil_images)
            m = genai.GenerativeModel(model_name)
            wait_for_gemini_rate_limit(base_interval=5.2)
            resp = m.generate_content(parts)
            raw_response = extract_genai_response_text(resp)
    except Exception as e:
        err_str = str(e).lower()
        if any(k in err_str for k in ["429", "quota", "resource_exhausted", "rate limit", "too many requests"]):
            raise DailyQuotaExhaustedError(str(e))
        raise RuntimeError(f"Gemini API error ({model_name}, provider={provider}): {e}")

    return {
        "raw_response": raw_response,
        "prediction": extract_answer_letter(raw_response),
        "tools_called": [],
    }


def evaluate_medrax_agent_with_memory(
    example: Dict[str, Any],
    figures_dir: Path,
    agent: Any,
    memory_context: str,
    thread_id: str = "1",
    model_name: str = "gemini-3.5-flash-lite",
) -> Dict[str, Any]:
    """MedRAX Agent evaluation augmented with retrieved KNN workflow memory."""
    from langchain_core.messages import HumanMessage
    from scripts.run_evaluation import (
        encode_image_base64,
        extract_message_text,
        extract_answer_letter,
        wait_for_gemini_rate_limit,
        DailyQuotaExhaustedError,
    )

    image_paths = example.get("images", [])
    if isinstance(image_paths, str):
        image_paths = [image_paths]

    figure_prompt = "Relevant image files:\n"
    content_list = []
    valid_map = {}

    for img_rel in image_paths:
        clean = img_rel.replace("figures/", "") if img_rel.startswith("figures/") else img_rel
        full_img_path = figures_dir / clean
        if full_img_path.exists():
            figure_prompt += f"- Local image path: {full_img_path}\n"
            valid_map[Path(clean).name] = str(full_img_path)
            valid_map[str(clean)] = str(full_img_path)
            valid_map[str(img_rel)] = str(full_img_path)
            if len(content_list) < 2:
                b64 = encode_image_base64(str(full_img_path))
                if b64:
                    content_list.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    })

    agent.current_case_images = valid_map

    base_instruction = (
        f"{figure_prompt}\n"
        f"Solve the following multiple-choice clinical question using chain of thought reasoning.\n"
        f"You have access to specialized chest radiology tools (classification, segmentation, VQA, report generation).\n"
        f"Use tools whenever appropriate to verify findings.\n\n"
        f"{example['question']}\n\n"
        f"End your final clinical answer explicitly with: 'Answer: X' (where X is A, B, C, D, E, or F)."
    )
    instruction = build_memory_augmented_instruction(base_instruction, memory_context)

    if content_list:
        messages = [HumanMessage(content=[{"type": "text", "text": instruction}] + content_list)]
    else:
        messages = [HumanMessage(content=instruction)]

    thread = {"configurable": {"thread_id": str(thread_id)}}
    final_content = ""
    tools_used = []

    for event in agent.workflow.stream({"messages": messages}, thread):
        for _, val in event.items():
            if isinstance(val, dict) and "messages" in val:
                for msg in val["messages"]:
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tools_used.append(tc.get("name", "tool"))
                    if msg.__class__.__name__ == "AIMessage":
                        msg_txt = extract_message_text(msg.content, msg)
                        if msg_txt:
                            final_content = msg_txt

    state = agent.workflow.get_state(thread)
    if not final_content and state and hasattr(state, "values") and "messages" in state.values:
        for msg in reversed(state.values["messages"]):
            if msg.__class__.__name__ == "AIMessage":
                msg_txt = extract_message_text(msg.content, msg)
                if msg_txt:
                    final_content = msg_txt
                    break

    pred_letter = extract_answer_letter(final_content)

    # Forced Final Synthesis fallback if agent stopped without explicit A-F
    if not pred_letter and hasattr(agent, "raw_model") and agent.raw_model is not None:
        tool_outputs = []
        if state and hasattr(state, "values") and "messages" in state.values:
            for msg in state.values["messages"]:
                if msg.__class__.__name__ == "ToolMessage" and getattr(msg, "content", None):
                    t_name = getattr(msg, "name", "tool")
                    tool_outputs.append(f"[{t_name}]: {str(msg.content)[:1500]}")
        synth_prompt = (
            f"{instruction}\n\n"
            f"Radiology Tool Findings:\n" + ("\n".join(tool_outputs) if tool_outputs else "No additional tool findings.") + "\n\n"
            f"Do NOT call any tools. Weigh your direct visual inspection of the chest radiograph(s) against the tool findings above, "
            f"state your concise clinical conclusion, and end explicitly with 'Answer: X' (where X is A, B, C, D, E, or F)."
        )
        wait_for_gemini_rate_limit(base_interval=5.2)
        try:
            synth_msg = (
                HumanMessage(content=[{"type": "text", "text": synth_prompt}] + content_list)
                if content_list
                else HumanMessage(content=synth_prompt)
            )
            synth_resp = agent.raw_model.invoke([synth_msg])
            synth_txt = extract_message_text(getattr(synth_resp, "content", ""), synth_resp)
            if synth_txt:
                final_content = synth_txt
                pred_letter = extract_answer_letter(final_content)
        except Exception as e_synth:
            err_str = str(e_synth).lower()
            if any(k in err_str for k in ["429", "quota", "resource_exhausted", "rate limit", "too many requests"]):
                raise DailyQuotaExhaustedError(str(e_synth))
            print(f"  [Warning] Synthesis fallback failed: {e_synth}")

    return {
        "raw_response": final_content,
        "prediction": pred_letter,
        "tools_called": list(set(tools_used)),
    }


def run_memory_benchmark(
    data_dir: str,
    output_dir: str,
    medrax_root: str = str(DEFAULT_MEDRAX_ROOT),
    mode: str = "medrax",
    model_name: str = "gemini-3.5-flash-lite",
    provider: str = "gemini",
    vertex_project: Optional[str] = None,
    vertex_location: str = "us-central1",
    embedder_backend: str = "sentence-transformer",
    embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 3,
    min_similarity: float = 0.25,
    max_composition_depth: int = 1,
    max_cases: Optional[int] = None,
    max_questions: Optional[int] = None,
    tool_list: Optional[List[str]] = None,
    device: str = "cuda",
    resume: bool = True,
    reset: bool = False,
    no_memory: bool = False,
    exclude_same_case: bool = False,
    dedup_threshold: Optional[float] = None,
    no_fallback: bool = False,
    memory_mode: str = "workflow",
    compact_every: int = 50,
    max_rules: int = 60,
    tool_governance: bool = False,
    gate_localization: bool = False,
) -> None:
    medrax_path = Path(medrax_root).resolve()
    _attach_medrax_path(medrax_path)

    from scripts.run_evaluation import (
        LETTERS,
        wait_for_gemini_rate_limit,
        DailyQuotaExhaustedError,
    )

    data_path = Path(data_dir).resolve()
    metadata_file = data_path / "metadata.jsonl"
    figures_dir = data_path / "figures"

    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    memory_dir = out_path / "memory_db"
    pred_file = out_path / "predictions.jsonl"
    trace_file = out_path / "memory_trace.jsonl"
    summary_file = out_path / "summary.json"

    if reset:
        for p in [pred_file, trace_file, summary_file]:
            if p.exists():
                p.unlink()
        if memory_dir.exists():
            import shutil
            shutil.rmtree(memory_dir)

    # Initialize FAISS Memory (workflow or hindsight) & Inducer/Reflector (skipped when --no-memory is set)
    memory = None
    inducer = None
    reflector = None
    tool_gov = None
    if not no_memory:
        embedder_kwargs = {"model_name": embedder_model} if embedder_backend == "sentence-transformer" else {}
        embedder = create_embedder(embedder_backend, **embedder_kwargs)
        if memory_mode == "hindsight":
            memory = HindsightMemoryStore(
                memory_dir=memory_dir,
                embedder=embedder,
                dedup_threshold=dedup_threshold if dedup_threshold is not None else 0.85,
                max_rules=max_rules,
            )
            reflector = HindsightReflector(
                model_name=model_name,
                provider=provider,
                vertex_project=vertex_project,
                vertex_location=vertex_location,
            )
        else:
            memory = FAISSWorkflowMemory(
                memory_dir=memory_dir,
                embedder=embedder,
                dedup_threshold=dedup_threshold,
            )
            inducer = WorkflowInducer(
                model_name=model_name,
                provider=provider,
                vertex_project=vertex_project,
                vertex_location=vertex_location,
            )
        if tool_governance:
            tool_gov = ToolGovernanceStore(memory_dir / "tool_governance.json")

    done_ids = set()
    existing_preds = []
    if resume and pred_file.exists():
        with open(pred_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    done_ids.add(str(item.get("question_id", "")))
                    existing_preds.append(item)
        print(f"[Resume] Found {len(done_ids)} evaluated questions and {len(memory) if memory is not None else 0} stored workflows.")

    rows = []
    with open(metadata_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if max_cases is not None:
        seen_cases = set()
        filtered = []
        for r in rows:
            cid = str(r.get("case_id", ""))
            if cid not in seen_cases and len(seen_cases) >= max_cases:
                continue
            seen_cases.add(cid)
            filtered.append(r)
        rows = filtered

    agent = None
    if mode == "medrax":
        prompt_file = medrax_path / "medrax" / "docs" / "system_prompts.txt"
        model_dir = os.getenv("MEDRAX_MODEL_DIR", str(medrax_path / "checkpoints"))
        if provider == "vertexai":
            from langchain_google_vertexai import ChatVertexAI
            from langgraph.checkpoint.memory import MemorySaver
            from main import build_tools
            from medrax.agent import Agent
            from medrax.utils import load_prompts_from_file

            prompts = load_prompts_from_file(str(prompt_file))
            tools_dict = build_tools(
                tool_list,
                model_dir=model_dir,
                temp_dir=str(medrax_path / "temp"),
                device=device,
            )
            model_instance = ChatVertexAI(
                model_name=model_name,
                project=vertex_project or os.getenv("GOOGLE_CLOUD_PROJECT"),
                location=vertex_location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
                temperature=0.7,
                max_retries=2,
            )
            agent = Agent(
                model_instance,
                tools=list(tools_dict.values()),
                log_tools=True,
                log_dir="logs",
                system_prompt=prompts["MEDICAL_ASSISTANT"],
                checkpointer=MemorySaver(),
            )
            print(f"[Init] MedRAX Agent using Vertex AI: {model_name} (location={vertex_location})")
        else:
            from main import initialize_agent
            agent, _ = initialize_agent(
                prompt_file=str(prompt_file),
                tools_to_use=tool_list,
                model_dir=model_dir,
                temp_dir=str(medrax_path / "temp"),
                device=device,
                model=model_name,
            )

    correct = sum(1 for p in existing_preds if p.get("is_correct"))
    total = len(existing_preds)
    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)
    for p in existing_preds:
        for c in (p.get("categories") or []):
            cat_total[c] += 1
            if p.get("is_correct"):
                cat_correct[c] += 1

    print(f"\n=======================================================")
    print(f" ChestAgentBench + FAISS Workflow Memory ({model_name})")
    print(f" Mode: {mode} | Memory: {'DISABLED' if no_memory else f'Top-{top_k}'} | Existing Workflows: {len(memory) if memory is not None else 0}")
    print(f"=======================================================\n")

    session_evaluated = 0
    for idx, row in enumerate(rows, 1):
        qid = str(row.get("question_id", ""))
        if qid in done_ids:
            continue
        if max_questions is not None and session_evaluated >= max_questions:
            print(f"[Cap] Reached --max-questions {max_questions}.")
            break

        gold_ans = str(row.get("answer", "")).strip().upper()
        raw_cats = row.get("categories") or row.get("category") or ""
        cats = [c.strip() for c in (raw_cats if isinstance(raw_cats, list) else str(raw_cats).split(",")) if c.strip()]

        # 1. RETRIEVE top-K entries from FAISS before solving (skipped when --no-memory)
        if no_memory or memory is None:
            retrieved = []
            retrieved_ids = []
            memory_context = ""
        elif memory_mode == "hindsight":
            retrieved = memory.retrieve_for_task(
                question=row["question"],
                categories=cats,
                k=top_k,
                min_similarity=min_similarity,
                exclude_case_id=str(row.get("case_id", "")) if exclude_same_case else None,
                gate_localization=True,
            )
            retrieved_ids = [r.rule_id for r, _ in retrieved]
            memory_context = memory.format_retrieved_context(retrieved)
        else:
            retrieved = memory.retrieve_knn(
                question=row["question"],
                categories=cats,
                k=top_k,
                min_similarity=min_similarity,
                exclude_case_id=str(row.get("case_id", "")) if exclude_same_case else None,
                gate_localization=gate_localization,
            )
            retrieved_ids = [wf.workflow_id for wf, _ in retrieved]
            memory_context = memory.format_retrieved_context(retrieved, max_composition_depth=max_composition_depth)

        if tool_gov is not None:
            gov_block = tool_gov.format_governance_prompt(cats)
            memory_context = f"{gov_block}\n\n{memory_context}".strip()

        # 2. SOLVE task
        try:
            if mode == "medrax":
                res = evaluate_medrax_agent_with_memory(
                    row, figures_dir, agent, memory_context, thread_id=f"mem_{idx}", model_name=model_name
                )
            else:
                res = evaluate_baseline_gemini_with_memory(
                    row,
                    figures_dir,
                    memory_context,
                    model_name=model_name,
                    provider=provider,
                    vertex_project=vertex_project,
                    vertex_location=vertex_location,
                )
        except DailyQuotaExhaustedError as q_err:
            print(f"\n[Quota Stop] {q_err}. Progress and FAISS memory safely saved.")
            break

        pred_letter = res.get("prediction")
        is_correct = (pred_letter == gold_ans)
        total += 1
        session_evaluated += 1
        if is_correct:
            correct += 1
        for c in cats:
            cat_total[c] += 1
            if is_correct:
                cat_correct[c] += 1

        # 3. UPDATE retrieval utility stats (+ tool governance if enabled)
        if memory is not None:
            memory.record_outcome(retrieved, is_correct=is_correct)
        if tool_gov is not None:
            tool_gov.record_tool_outcome(res.get("tools_called", []), cats, is_correct=is_correct)

        # 4. INDUCE / REFLECT
        induced_id = None
        if not no_memory and memory is not None:
            rate_fn = (
                (lambda: wait_for_gemini_rate_limit(base_interval=5.2))
                if provider == "gemini"
                else None
            )
            if memory_mode == "hindsight" and reflector is not None:
                try:
                    new_rule = reflector.reflect(
                        question=row["question"],
                        categories=cats,
                        prediction=pred_letter,
                        gold_answer=gold_ans,
                        is_correct=is_correct,
                        reasoning=res.get("raw_response", ""),
                        case_id=str(row.get("case_id", "")),
                        rate_limit_fn=rate_fn,
                    )
                    if new_rule is not None:
                        added = memory.add_rule(new_rule, save=True)
                        induced_id = added.rule_id if added is not None else None
                except DailyQuotaExhaustedError as q_err:
                    print(f"\n[Quota Stop during reflection] {q_err}. Saving prediction first.")
                    induced_id = None
                if compact_every > 0 and total % compact_every == 0:
                    memory.compact_memory()
            elif is_correct and inducer is not None:
                new_wf_id = memory.next_workflow_id()
                try:
                    new_wf = inducer.induce_workflow(
                        workflow_id=new_wf_id,
                        question=row["question"],
                        categories=cats,
                        tools_called=res.get("tools_called", []),
                        agent_reasoning=res.get("raw_response", ""),
                        gold_answer=gold_ans,
                        question_id=qid,
                        case_id=str(row.get("case_id", "")),
                        retrieved_workflows=retrieved,
                        rate_limit_fn=rate_fn,
                        allow_fallback=not no_fallback,
                    )
                    if new_wf is not None:
                        added = memory.add_workflow(new_wf, save=True)
                        induced_id = added.workflow_id if added is not None else None
                except DailyQuotaExhaustedError as q_err:
                    print(f"\n[Quota Stop during induction] {q_err}. Saving prediction first.")
                    induced_id = None

        record = {
            "question_id": qid,
            "case_id": row.get("case_id"),
            "gold_answer": gold_ans,
            "prediction": pred_letter,
            "is_correct": is_correct,
            "categories": cats,
            "tools_called": res.get("tools_called", []),
            "retrieved_workflows": [
                {"id": (item.rule_id if memory_mode == "hindsight" else item.workflow_id), "score": round(sc, 4)}
                for item, sc in retrieved
            ],
            "induced_workflow_id": induced_id,
            "memory_size_after": len(memory) if memory is not None else 0,
            "raw_response": res.get("raw_response", ""),
            "timestamp": datetime.utcnow().isoformat(),
        }

        with open(pred_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())

        mem_after = len(memory) if memory is not None else 0
        trace_entry = {
            "step": total,
            "question_id": qid,
            "memory_before_size": mem_after - (1 if induced_id else 0),
            "retrieved_ids": retrieved_ids,
            "is_correct": is_correct,
            "induced_workflow_id": induced_id,
            "memory_after_size": mem_after,
        }
        with open(trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace_entry) + "\n")

        status_icon = "SUCCESS" if is_correct else "FAILURE"
        print(
            f"[{total}] {qid} | {status_icon} (pred={pred_letter}, gold={gold_ans}) "
            f"| Retrieved={retrieved_ids} | Induced={induced_id} | MemSize={mem_after}"
        )

    mem_total = len(memory) if memory is not None else 0
    summary = {
        "model": model_name,
        "mode": mode,
        "no_memory": no_memory,
        "total_evaluated": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "total_workflows_stored": mem_total,
        "per_category_accuracy": {
            c: round(cat_correct[c] / cat_total[c], 4) if cat_total[c] else 0.0
            for c in sorted(cat_total.keys())
        },
        "updated_at": datetime.utcnow().isoformat(),
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone! Accuracy: {summary['accuracy']:.2%} ({correct}/{total}) | Workflows stored: {mem_total}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ChestAgentBench with FAISS Workflow Memory (Gemini 3.5 Flash Lite)")
    parser.add_argument("--data-dir", required=True, help="Path to ChestAgentBench data directory (containing metadata.jsonl and figures/)")
    parser.add_argument("--output-dir", required=True, help="Output directory for predictions, memory_db, and summary")
    parser.add_argument("--medrax-root", default=str(DEFAULT_MEDRAX_ROOT), help="Path to MedRAX-ChestAgentBench repo")
    parser.add_argument("--mode", choices=["medrax", "baseline"], default="medrax")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--provider", choices=["gemini", "vertexai"], default="gemini", help="gemini (AI Studio API key) or vertexai (Google Cloud Vertex AI)")
    parser.add_argument("--vertex-project", default=None, help="GCP Project ID for Vertex AI (or set GOOGLE_CLOUD_PROJECT)")
    parser.add_argument("--vertex-location", default="us-central1", help="GCP region for Vertex AI (e.g. us-central1, global)")
    parser.add_argument("--embedder", choices=["sentence-transformer", "gemini", "hashing"], default="sentence-transformer")
    parser.add_argument("--embedder-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-sim", type=float, default=0.25)
    parser.add_argument("--max-composition-depth", type=int, default=1)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--tools", nargs="+", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--no-memory", action="store_true", help="Run baseline without FAISS retrieval or workflow induction")
    parser.add_argument("--exclude-same-case", action="store_true", help="Exclude workflows induced from the same case_id during retrieval")
    parser.add_argument("--dedup-threshold", type=float, default=None, help="Cosine similarity threshold (e.g. 0.88) to skip storing duplicate workflows")
    parser.add_argument("--no-fallback", action="store_true", help="Do not store generic fallback workflows when JSON induction fails")
    parser.add_argument("--memory-mode", choices=["workflow", "hindsight"], default="workflow", help="workflow (V1/V2) or hindsight (V3 failure+success reflection + compaction)")
    parser.add_argument("--compact-every", type=int, default=50, help="Compact Hindsight memory every N questions")
    parser.add_argument("--max-rules", type=int, default=60, help="Maximum rules retained after Hindsight compaction")
    parser.add_argument("--tool-governance", action="store_true", help="Enable Hindsight per-tool reliability tracking for MedRAX (V3-B)")
    parser.add_argument("--gate-localization", action="store_true", help="Skip workflow retrieval on localization-only questions")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_memory_benchmark(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        medrax_root=args.medrax_root,
        mode=args.mode,
        model_name=args.model,
        provider=args.provider,
        vertex_project=args.vertex_project,
        vertex_location=args.vertex_location,
        embedder_backend=args.embedder,
        embedder_model=args.embedder_model,
        top_k=args.top_k,
        min_similarity=args.min_sim,
        max_composition_depth=args.max_composition_depth,
        max_cases=args.max_cases,
        max_questions=args.max_questions,
        tool_list=args.tools,
        device=args.device,
        reset=args.reset,
        no_memory=args.no_memory,
        exclude_same_case=args.exclude_same_case,
        dedup_threshold=args.dedup_threshold,
        no_fallback=args.no_fallback,
        memory_mode=args.memory_mode,
        compact_every=args.compact_every,
        max_rules=args.max_rules,
        tool_governance=args.tool_governance,
        gate_localization=args.gate_localization,
    )
