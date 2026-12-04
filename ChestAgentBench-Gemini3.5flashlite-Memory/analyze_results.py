"""
Error & Workflow Memory Analysis Script
---------------------------------------
Compares Baseline (no memory) vs. Memory-enabled `predictions.jsonl` and
audits `memory_db/workflows.json` to diagnose:
  1. Overall accuracy & exact McNemar two-sided p-value
  2. Contingency table (both_correct, fixed, regressed, both_wrong)
  3. Per-category breakdown
  4. Similarity-score distribution (fixed vs. regressed)
  5. Same-case retrieval rate (source_case_id == current case_id)
  6. Workflow quality audit (compositional count, fallbacks, utility)
  7. Exports all 61+ changed questions to JSON for qualitative review
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Any, List


def exact_mcnemar_pvalue(n_fixed: int, n_regressed: int) -> float:
    """Two-sided exact binomial test (McNemar) on discordant pairs."""
    n = n_fixed + n_regressed
    if n == 0:
        return 1.0
    k = min(n_fixed, n_regressed)
    # Sum binomial probabilities for i = 0..k and double for two-sided test
    total_prob = 0.0
    for i in range(k + 1):
        total_prob += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * total_prob)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def analyze(
    baseline_pred_path: Path,
    memory_pred_path: Path,
    workflows_json_path: Path,
    export_json_path: Path | None = None,
) -> Dict[str, Any]:
    base_rows = load_jsonl(baseline_pred_path)
    mem_rows = load_jsonl(memory_pred_path)

    base_by_qid = {str(r["question_id"]): r for r in base_rows}
    mem_by_qid = {str(r["question_id"]): r for r in mem_rows}
    common_qids = [qid for qid in mem_by_qid if qid in base_by_qid]

    workflows: Dict[str, Dict[str, Any]] = {}
    if workflows_json_path.exists():
        with open(workflows_json_path, "r", encoding="utf-8") as f:
            raw_store = json.load(f)
        items = raw_store.get("rules", []) if isinstance(raw_store, dict) else raw_store
        for wf in items:
            wid = wf.get("workflow_id") or wf.get("rule_id")
            if wid:
                workflows[str(wid)] = wf

    both_correct, fixed, regressed, both_wrong = [], [], [], []
    cat_stats = defaultdict(lambda: {"n": 0, "base_ok": 0, "mem_ok": 0, "fixed": 0, "regressed": 0})
    sim_buckets = defaultdict(lambda: {"n": 0, "fixed": 0, "regressed": 0, "mem_ok": 0, "base_ok": 0})

    same_case_counts = {"fixed": 0, "regressed": 0, "both_correct": 0, "both_wrong": 0}
    changed_records = []

    for qid in common_qids:
        b = base_by_qid[qid]
        m = mem_by_qid[qid]
        b_ok = bool(b.get("is_correct"))
        m_ok = bool(m.get("is_correct"))
        case_id = str(m.get("case_id", ""))

        retrieved = m.get("retrieved_workflows") or []
        top_sim = float(retrieved[0]["score"]) if retrieved else None
        has_same_case = any(
            str(workflows.get(r["id"], {}).get("source_case_id", "")) == case_id
            for r in retrieved
            if r["id"] in workflows
        )

        if b_ok and m_ok:
            outcome = "both_correct"
            both_correct.append(qid)
        elif not b_ok and m_ok:
            outcome = "fixed"
            fixed.append(qid)
        elif b_ok and not m_ok:
            outcome = "regressed"
            regressed.append(qid)
        else:
            outcome = "both_wrong"
            both_wrong.append(qid)

        if has_same_case:
            same_case_counts[outcome] += 1

        for cat in (m.get("categories") or []):
            c = cat.strip().lower()
            cat_stats[c]["n"] += 1
            if b_ok:
                cat_stats[c]["base_ok"] += 1
            if m_ok:
                cat_stats[c]["mem_ok"] += 1
            if outcome == "fixed":
                cat_stats[c]["fixed"] += 1
            elif outcome == "regressed":
                cat_stats[c]["regressed"] += 1

        # Similarity bucket
        if top_sim is None:
            bucket = "none (no retrieval)"
        elif top_sim < 0.45:
            bucket = "<0.45"
        elif top_sim < 0.60:
            bucket = "0.45-0.60"
        elif top_sim < 0.75:
            bucket = "0.60-0.75"
        else:
            bucket = ">=0.75"

        sim_buckets[bucket]["n"] += 1
        if b_ok:
            sim_buckets[bucket]["base_ok"] += 1
        if m_ok:
            sim_buckets[bucket]["mem_ok"] += 1
        if outcome == "fixed":
            sim_buckets[bucket]["fixed"] += 1
        elif outcome == "regressed":
            sim_buckets[bucket]["regressed"] += 1

        if outcome in ("fixed", "regressed"):
            changed_records.append({
                "question_id": qid,
                "case_id": case_id,
                "outcome": outcome,
                "categories": m.get("categories", []),
                "gold_answer": m.get("gold_answer"),
                "baseline_prediction": b.get("prediction"),
                "memory_prediction": m.get("prediction"),
                "same_case_retrieved": has_same_case,
                "retrieved_workflows": [
                    {
                        "id": r["id"],
                        "score": r["score"],
                        "title": workflows.get(r["id"], {}).get("title", ""),
                        "source_case_id": workflows.get(r["id"], {}).get("source_case_id", ""),
                        "sub_workflows": workflows.get(r["id"], {}).get("sub_workflows", []),
                    }
                    for r in retrieved
                ],
                "baseline_reasoning": b.get("raw_response", "")[:1200],
                "memory_reasoning": m.get("raw_response", "")[:1200],
            })

    n_total = len(common_qids)
    base_acc = (len(both_correct) + len(regressed)) / n_total if n_total else 0.0
    mem_acc = (len(both_correct) + len(fixed)) / n_total if n_total else 0.0
    p_val = exact_mcnemar_pvalue(len(fixed), len(regressed))

    # Workflow audit
    n_wf = len(workflows)
    n_comp = sum(1 for w in workflows.values() if w.get("sub_workflows"))
    n_fallback = sum(1 for w in workflows.values() if str(w.get("title", "")).startswith("Radiology Workflow ("))
    wf_with_ret = [w for w in workflows.values() if w.get("retrieval_count", 0) > 0]
    wf_sorted_helpful = sorted(wf_with_ret, key=lambda w: (w.get("helpful_count", 0), -w.get("retrieval_count", 0)), reverse=True)
    wf_low_util = sorted(
        [w for w in wf_with_ret if w.get("retrieval_count", 0) >= 3],
        key=lambda w: (w.get("helpful_count", 0) / max(1, w.get("retrieval_count", 1)), -w.get("retrieval_count", 0)),
    )

    # Print Report
    print("=" * 68)
    print(f"PAIRED ANALYSIS ({n_total} matched questions)")
    print("=" * 68)
    print(f"Baseline (No Memory): {base_acc:.2%} ({len(both_correct) + len(regressed)}/{n_total})")
    print(f"With FAISS Memory   : {mem_acc:.2%} ({len(both_correct) + len(fixed)}/{n_total}) | Delta: {(mem_acc - base_acc)*100:+.2f} pp")
    print(f"Contingency         : BothOK={len(both_correct)} | Fixed={len(fixed)} | Regressed={len(regressed)} | BothWrong={len(both_wrong)}")
    print(f"McNemar exact p-val : {p_val:.4f}")

    print("\n--- Same-Case Retrieval Check (source_case_id == current case_id) ---")
    print(f"Fixed with same-case WF    : {same_case_counts['fixed']} / {len(fixed)}")
    print(f"Regressed with same-case WF: {same_case_counts['regressed']} / {len(regressed)}")
    print(f"BothOK with same-case WF   : {same_case_counts['both_correct']} / {len(both_correct)}")

    print("\n--- Accuracy by Top-1 Similarity Bucket ---")
    for bkt in ["none (no retrieval)", "<0.45", "0.45-0.60", "0.60-0.75", ">=0.75"]:
        s = sim_buckets.get(bkt)
        if not s or s["n"] == 0:
            continue
        b_a = s["base_ok"] / s["n"]
        m_a = s["mem_ok"] / s["n"]
        print(f"  {bkt:20s}: n={s['n']:3d} | Base={b_a:.1%} -> Mem={m_a:.1%} ({(m_a-b_a)*100:+.1f} pp) | Fixed={s['fixed']} Regr={s['regressed']}")

    print("\n--- Per-Category Breakdown ---")
    for c in sorted(cat_stats.keys()):
        s = cat_stats[c]
        b_a = s["base_ok"] / s["n"]
        m_a = s["mem_ok"] / s["n"]
        print(f"  {c:18s}: n={s['n']:3d} | Base={b_a:.1%} -> Mem={m_a:.1%} ({(m_a-b_a)*100:+.1f} pp) | +{s['fixed']} / -{s['regressed']}")

    print("\n--- Workflow Store Audit ---")
    print(f"Total workflows: {n_wf} | Compositional (has sub_workflows): {n_comp} | Fallbacks: {n_fallback}")
    print("Top-5 Most Helpful Workflows:")
    for w in wf_sorted_helpful[:5]:
        rc = w.get("retrieval_count", 0)
        hc = w.get("helpful_count", 0)
        wid = w.get("workflow_id") or w.get("rule_id") or "?"
        print(f"  {wid:4s} | helpful={hc}/{rc} ({hc/max(1,rc):.0%}) | {w.get('title','')[:60]}")
    print("Top-5 Lowest-Utility Workflows (retrieved >= 3 times):")
    for w in wf_low_util[:5]:
        rc = w.get("retrieval_count", 0)
        hc = w.get("helpful_count", 0)
        wid = w.get("workflow_id") or w.get("rule_id") or "?"
        print(f"  {wid:4s} | helpful={hc}/{rc} ({hc/max(1,rc):.0%}) | {w.get('title','')[:60]}")

    if export_json_path:
        export_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(export_json_path, "w", encoding="utf-8") as f:
            json.dump(changed_records, f, indent=2, ensure_ascii=False)
        print(f"\nExported {len(changed_records)} changed records to: {export_json_path}")

    return {
        "n_total": n_total,
        "base_acc": base_acc,
        "mem_acc": mem_acc,
        "fixed": len(fixed),
        "regressed": len(regressed),
        "p_value": p_val,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze Baseline vs. FAISS Memory ChestAgentBench runs")
    parser.add_argument("--baseline-preds", required=True)
    parser.add_argument("--memory-preds", required=True)
    parser.add_argument("--workflows-json", required=True)
    parser.add_argument("--export-changed", default=None)
    args = parser.parse_args()

    analyze(
        baseline_pred_path=Path(args.baseline_preds),
        memory_pred_path=Path(args.memory_preds),
        workflows_json_path=Path(args.workflows_json),
        export_json_path=Path(args.export_changed) if args.export_changed else None,
    )
