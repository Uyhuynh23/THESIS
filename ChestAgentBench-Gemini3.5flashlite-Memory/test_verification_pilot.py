"""Offline contract tests; never initialize a provider or download embeddings."""
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

try:
    import run_verification_pilot as pilot
except ImportError:
    pilot = None


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(pilot, "verification pilot runner must exist")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        (self.data / "figures").mkdir()
        Image.new("RGB", (8, 8), "white").save(self.data / "figures/figure_1.png")
        self.rows = [dict(case_id=str(i), question_id=f"q{i}",
                          question="Inspect Figure 1.\nA) Clear lungs and normal heart.\nB) Left opacity.",
                          images=["figures/figure_1.png"], answer="A",
                          explanation="PRIVATE GOLD EXPLANATION", categories="localization,comparison")
                     for i in range(8)]
        self.metadata = self.data / "metadata.jsonl"
        self.metadata.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
        self.bank = self.root / "workflows.json"
        self.bank.write_text("[]", encoding="utf-8")
        self.out = self.root / "out"

    def prepare(self, **kw):
        return pilot.prepare(self.data, self.bank, self.out, dev_cases=6, eval_cases=2,
                             seed=42, embedder="hashing", min_sim=-1, **kw)

    def test_case_split_is_deterministic_and_excludes_later_cases(self):
        manifest = self.prepare()
        self.assertEqual(len(manifest["evaluation_case_ids"]), 2)
        self.assertEqual(len(manifest["memory_source_case_ids"]), 4)
        self.assertTrue(set(manifest["evaluation_case_ids"]).isdisjoint(manifest["memory_source_case_ids"]))
        self.assertEqual(set(manifest["development_case_ids"]), set(map(str, range(6))))
        self.assertEqual(manifest, self.prepare())

    def test_filter_rejects_all_transitive_ancestors_missing_refs_and_cycles(self):
        def wf(i, case="allowed", subs=()):
            return dict(workflow_id=i, source_case_id=case, sub_workflows=list(subs))
        bank = [wf("safe"), wf("bad", "eval"), wf("parent", subs=["bad"]),
                wf("grandparent", subs=["parent"]), wf("missing", subs=["absent"]),
                wf("x", subs=["y"]), wf("y", subs=["x"]), wf("above", subs=["x"])]
        kept, rejected = pilot.filter_workflows(bank, {"allowed"})
        self.assertEqual([w["workflow_id"] for w in kept], ["safe"])
        self.assertEqual(len(rejected), 7)
        with self.assertRaises(ValueError):
            pilot.filter_workflows([wf("same"), wf("same")], {"allowed"})

    def test_prepare_guards_source_artifacts_configuration_and_image_content(self):
        original = self.bank.read_bytes()
        self.prepare()
        self.assertEqual(original, self.bank.read_bytes())
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.prepare(temperature=0.8)
        Image.new("RGB", (8, 8), "black").save(self.data / "figures/figure_1.png")
        with self.assertRaisesRegex(ValueError, "image|incompatible"):
            pilot.run(self.out, ["A"], client=self.fake())

    def test_preflight_rejects_missing_corrupt_and_traversing_images(self):
        for image in ["figures/missing.png", "../outside.png", "C:/outside.png"]:
            self.rows[0]["images"] = [image]
            self.metadata.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
            with self.assertRaises((ValueError, FileNotFoundError)):
                self.prepare()

    def fake(self):
        calls = []
        def generate(request):
            calls.append(request)
            if request["stage"] == "observe":
                text = json.dumps({"observations": [{"figure": "Figure 1", "findings": ["Clear lungs"], "uncertainties": []}]})
            elif request["stage"] == "verify":
                options = pilot.parse_options(self.rows[0]["question"])
                text = json.dumps({"options": [{"letter": key, "text": value,
                    "clauses": [{"text": c, "status": "supported" if key == "A" else "contradicted", "evidence": "Figure 1"}
                                for c in pilot.option_clauses(value)]} for key, value in options.items()], "final_prediction": "A"})
            else:
                text = "Brief assessment. Answer: B"
            return {"text": text, "usage": {"total_token_count": 11}}
        generate.calls = calls
        return generate

    def test_call_budget_resume_arm_routing_gold_isolation_and_analysis(self):
        self.prepare()
        client = self.fake()
        pilot.run(self.out, ["A", "B", "C", "D"], max_questions=1, max_calls=3, client=client)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual([r["stage"] for r in client.calls], ["solve", "solve", "observe"])
        pilot.run(self.out, ["A", "B", "C", "D"], max_questions=1, client=client)
        self.assertEqual(len(client.calls), 8)
        pilot.run(self.out, ["A", "B", "C", "D"], max_questions=1, client=client)
        self.assertEqual(len(client.calls), 8)
        for request in client.calls:
            self.assertNotIn("PRIVATE GOLD", request["prompt"])
            self.assertNotIn('"answer"', request["prompt"])
            if request["stage"] in ("observe", "verify"):
                self.assertNotIn("RETRIEVED RADIOLOGY", request["prompt"])
        report = pilot.analyze(self.out)
        self.assertEqual(report["arms"]["C"]["correct"], 1)
        self.assertEqual(report["comparisons_vs_A"]["C"]["fixed"], 1)
        self.assertEqual(report["comparisons_vs_A"]["C"]["denominator"], 1)
        self.assertEqual(report["arms"]["D"]["verifier_changed"], 1)
        self.assertFalse(report["arms"]["A"]["complete"])
        self.assertEqual(report["comparisons"]["D_vs_C"]["denominator"], 1)
        self.assertEqual(report["comparisons"]["D_vs_B"]["denominator"], 1)

    def test_frozen_memory_is_shared_only_by_B_solve_and_D_draft(self):
        manifest = self.prepare()
        source_case = manifest["memory_source_case_ids"][0]
        self.out = self.root / "memory-out"
        self.bank.write_text(json.dumps([dict(workflow_id="W1", source_case_id=source_case, source_question_id=f"q{source_case}",
            title="MEMORY_ONLY_MARKER", trigger_description="Inspect lungs", task_categories=["localization"],
            steps=[dict(step_number=1, action="Compare sides")], retrieval_count=8, helpful_count=5)]), encoding="utf-8")
        source_predictions = self.root / "source_predictions.jsonl"
        source_predictions.write_text(json.dumps(dict(question_id=f"q{source_case}", case_id=source_case,
            is_correct=True, induced_workflow_id="W1", retrieved_workflows=[])) + "\n", encoding="utf-8")
        original = self.bank.read_bytes()
        self.prepare(source_predictions=source_predictions)
        client = self.fake()
        pilot.run(self.out, ["A", "B", "C", "D"], max_questions=1, client=client)
        marked = [(r["arm"], r["stage"]) for r in client.calls if "MEMORY_ONLY_MARKER" in r["prompt"]]
        self.assertEqual(marked, [("B", "solve"), ("D", "draft")])
        self.assertEqual(len((self.out / "contexts.jsonl").read_text().splitlines()), 1)
        self.assertEqual(self.bank.read_bytes(), original)

    def test_implicit_induction_parents_exclude_evaluation_influenced_workflows(self):
        manifest = self.prepare()
        source = manifest["memory_source_case_ids"][0]
        evaluation = manifest["evaluation_case_ids"][0]
        bank = [dict(workflow_id="W1", source_case_id=evaluation, source_question_id=f"q{evaluation}", sub_workflows=[]),
                dict(workflow_id="W2", source_case_id=source, source_question_id=f"q{source}", sub_workflows=[])]
        self.bank.write_text(json.dumps(bank), encoding="utf-8")
        provenance = self.root / "provenance.jsonl"
        provenance.write_text("".join(json.dumps(p) + "\n" for p in [
            dict(question_id=f"q{evaluation}", case_id=evaluation, is_correct=True, induced_workflow_id="W1", retrieved_workflows=[]),
            dict(question_id=f"q{source}", case_id=source, is_correct=True, induced_workflow_id="W2", retrieved_workflows=[{"id": "W1", "score": 0.7}])]), encoding="utf-8")
        self.out = self.root / "implicit-out"
        result = self.prepare(source_predictions=provenance)
        self.assertEqual(result["provenance_parents"]["W2"], ["W1"])
        self.assertEqual(json.loads((self.out / "filtered_workflows.json").read_text()), [])
        self.assertEqual(set(result["rejected_workflow_ids"]), {"W1", "W2"})
        self.assertTrue(result["source_sha256"]["source_predictions"])

    def test_nonempty_bank_without_source_predictions_fails_closed(self):
        self.bank.write_text(json.dumps([dict(workflow_id="W1", source_case_id="0")]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "provenance|predictions"):
            self.prepare()

    def test_manifest_and_valid_json_stage_tampering_are_rejected(self):
        self.prepare()
        manifest_path = self.out / "manifest.json"
        original = manifest_path.read_text(encoding="utf-8")
        manifest = json.loads(original)
        manifest["config"]["temperature"] = 0.9
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest|incompatible"):
            pilot.run(self.out, ["A"], client=self.fake())
        manifest_path.write_text(original, encoding="utf-8")
        pilot.run(self.out, ["A"], max_questions=1, client=self.fake())
        stage_path = self.out / "stages.jsonl"
        stage = json.loads(stage_path.read_text(encoding="utf-8"))
        stage["temperature"] = 1.0
        stage_path.write_text(json.dumps(stage) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stage|Stage|request"):
            pilot.analyze(self.out)

    def test_resume_after_final_stage_does_not_recall_provider(self):
        self.prepare()
        client = self.fake()
        pilot.run(self.out, ["C"], max_questions=1, client=client)
        (self.out / "predictions.jsonl").write_text("", encoding="utf-8")
        pilot.run(self.out, ["C"], max_questions=1, client=client)
        self.assertEqual(len(client.calls), 3)
        pilot.run(self.out, ["C"], max_questions=2, max_calls=1, client=client)
        self.assertEqual(len(client.calls), 4)

    def test_partial_pairing_uses_only_common_question_ids(self):
        self.prepare()
        client = self.fake()
        pilot.run(self.out, ["B"], max_questions=2, client=client)
        pilot.run(self.out, ["D"], max_questions=1, client=client)
        comparison = pilot.analyze(self.out)["comparisons"]["D_vs_B"]
        self.assertEqual(comparison["denominator"], 1)
        self.assertEqual(comparison["unpaired_baseline"], 1)
        self.assertEqual(comparison["unpaired_arm"], 0)
        self.assertEqual(comparison["fixed"], 1)

    def test_provider_exception_is_audited_without_poisoning_analysis(self):
        self.prepare()
        def failed(request):
            raise RuntimeError("quota")
        with self.assertRaisesRegex(RuntimeError, "quota"):
            pilot.run(self.out, ["A"], max_questions=1, client=failed)
        self.assertEqual(pilot.analyze(self.out)["arms"]["A"]["failed_calls"], 1)

    def test_stage_usage_latency_and_failure_audit_are_fingerprinted(self):
        self.prepare()
        pilot.run(self.out, ["C"], max_questions=1, max_calls=1, client=self.fake())
        path = self.out / "stages.jsonl"
        original = path.read_text(encoding="utf-8")
        for field, value in [("usage", {"total_token_count": 999}), ("elapsed_seconds", 999.0)]:
            record = json.loads(original)
            record[field] = value
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint|hash"):
                pilot.analyze(self.out)
        path.write_text(original, encoding="utf-8")
        def failed(request):
            raise RuntimeError("quota")
        with self.assertRaises(RuntimeError):
            pilot.run(self.out, ["B"], max_questions=1, client=failed)
        failed_path = self.out / "failed_stages.jsonl"
        record = json.loads(failed_path.read_text(encoding="utf-8"))
        record["elapsed_seconds"] = 888.0
        failed_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "fingerprint|hash"):
            pilot.analyze(self.out)

    def test_corrupt_image_bytes_fail_preflight(self):
        (self.data / "figures/figure_1.png").write_bytes(b"not an image")
        with self.assertRaises((ValueError, OSError)):
            self.prepare()

    def test_verify_rejects_rewritten_options_and_out_of_range_answers(self):
        self.prepare()
        client = self.fake()
        def bad(request):
            response = client(request)
            if request["stage"] == "verify":
                value = json.loads(response["text"])
                value["options"][0]["text"] = "rewritten"
                response["text"] = json.dumps(value)
            return response
        with self.assertRaisesRegex(ValueError, "option"):
            pilot.run(self.out, ["C"], max_questions=1, client=bad)
        report = pilot.analyze(self.out)
        self.assertEqual(report["arms"]["C"]["failed_calls"], 1)
        self.assertEqual(report["arms"]["C"]["calls"], 3)
        with self.assertRaisesRegex(ValueError, "retry-invalid"):
            pilot.run(self.out, ["C"], max_questions=1, client=client)
        pilot.run(self.out, ["C"], max_questions=1, client=client, retry_invalid=True, max_calls=1)
        self.assertEqual(len(client.calls), 4)
        self.assertEqual([r["stage"] for r in client.calls], ["observe", "draft", "verify", "verify"])
        prediction = json.loads((self.out / "predictions.jsonl").read_text())
        self.assertEqual(prediction["calls"], 4)
        self.assertEqual(prediction["selected_option_contradiction_count"], 0)
        self.assertGreater(prediction["contradiction_count"], 0)
        self.assertEqual(pilot.analyze(self.out)["arms"]["C"]["calls"], 4)
        with self.assertRaisesRegex(ValueError, "option|prediction"):
            pilot.extract_prediction("Answer: F", {"A": "yes", "B": "no"})

    def test_corrupt_and_duplicate_jsonl_are_rejected(self):
        self.prepare()
        client = self.fake()
        pilot.run(self.out, ["A"], max_questions=1, client=client)
        path = self.out / "predictions.jsonl"
        path.write_text(path.read_text() * 2, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pilot.run(self.out, ["A"], client=client)
        path.write_text("{bad json\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSONL|JSON"):
            pilot.analyze(self.out)


if __name__ == "__main__":
    unittest.main()
