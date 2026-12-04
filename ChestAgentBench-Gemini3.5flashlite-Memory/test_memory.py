import tempfile
import unittest
from pathlib import Path

from embedder import create_embedder
from memory_store import FAISSWorkflowMemory
from workflow_schema import Workflow, WorkflowStep
from inducer import _extract_json_block, WorkflowInducer, extract_genai_response_text
from hindsight_memory import HindsightMemoryStore, BeliefRule, ToolGovernanceStore


class TestFAISSWorkflowMemory(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.mem_dir = Path(self.tmp_dir.name) / "memory_db"
        self.embedder = create_embedder("hashing", dimension=384)
        self.memory = FAISSWorkflowMemory(memory_dir=self.mem_dir, embedder=self.embedder)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_add_retrieve_and_persistence(self):
        w1 = Workflow(
            workflow_id="W1",
            title="Cavitary Nodule Localization & Laterality Check",
            task_categories=["localization", "comparison"],
            trigger_description="Use when locating nodular infiltrates or cavitation across left and right lungs.",
            steps=[
                WorkflowStep(1, "Run phrase grounding for nodular infiltrate and cavitation.", tool="xray_phrase_grounding"),
                WorkflowStep(2, "Verify laterality (left vs right lung) visually.", tool="visual_inspection"),
            ],
            tools_used=["xray_phrase_grounding"],
        )
        w2 = Workflow(
            workflow_id="W2",
            title="Pleural Effusion Differential Diagnosis",
            task_categories=["classification", "diagnosis"],
            trigger_description="Use when distinguishing pleural effusion, cardiomegaly, and pneumonia.",
            steps=[
                WorkflowStep(1, "Run chest X-ray classifier for effusion and opacity probabilities.", tool="chest_xray_classifier"),
                WorkflowStep(2, "Check costophrenic angles visually.", tool="visual_inspection"),
            ],
            tools_used=["chest_xray_classifier"],
        )
        self.memory.add_workflow(w1)
        self.memory.add_workflow(w2)
        self.assertEqual(len(self.memory), 2)

        # Query about nodule localization should rank W1 first
        results = self.memory.retrieve_knn(
            question="Which lung has more prominent nodular infiltrates and cavitation?\nA) Right\nB) Left",
            categories=["localization", "comparison"],
            k=2,
            min_similarity=-1.0,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0].workflow_id, "W1")

        # Reload from disk and verify FAISS index + metadata persist
        reloaded = FAISSWorkflowMemory(memory_dir=self.mem_dir, embedder=self.embedder)
        self.assertEqual(len(reloaded), 2)
        self.assertEqual(reloaded.index.ntotal, 2)

    def test_compositional_workflow_formatting(self):
        w1 = Workflow(
            workflow_id="W1",
            title="Base Localization",
            task_categories=["localization"],
            trigger_description="Locate lesion side.",
            steps=[WorkflowStep(1, "Run grounding tool.", tool="xray_phrase_grounding")],
        )
        w3 = Workflow(
            workflow_id="W3",
            title="Compositional Cavitation Diagnosis",
            task_categories=["localization", "diagnosis"],
            trigger_description="Combine localization with septic embolism differential.",
            sub_workflows=["W1"],
            steps=[WorkflowStep(1, "Execute W1 then correlate with clinical history.", tool="chest_xray_classifier")],
        )
        self.memory.add_workflow(w1)
        self.memory.add_workflow(w3)

        formatted = w3.format_for_prompt(workflow_lookup=self.memory.workflow_map, similarity_score=0.91, max_depth=1)
        self.assertIn("Composes Sub-Workflows**: W1", formatted)
        self.assertIn("Referenced Sub-Workflow W1 (Base Localization)", formatted)

    def test_json_extraction_and_fallback(self):
        raw = '```json\n{"workflow_id": "W1", "title": "Test", "steps": []}\n```'
        parsed = _extract_json_block(raw)
        self.assertEqual(parsed["workflow_id"], "W1")

        fb = WorkflowInducer._fallback_workflow(
            workflow_id="W5",
            question="Is there cardiomegaly?",
            categories=["classification"],
            tools_called=["chest_xray_classifier"],
            question_id="q1",
            case_id="c1",
        )
        self.assertEqual(fb.workflow_id, "W5")
        self.assertGreaterEqual(len(fb.steps), 2)

    def test_exclude_same_case_and_dedup(self):
        dedup_mem = FAISSWorkflowMemory(
            memory_dir=Path(self.tmp_dir.name) / "dedup_db",
            embedder=self.embedder,
            dedup_threshold=0.95,
        )
        w1 = Workflow(
            workflow_id="W1",
            title="Lung Nodule Localization",
            task_categories=["localization"],
            trigger_description="Locate nodular infiltrates in left vs right lung.",
            steps=[WorkflowStep(1, "Compare left and right lung zones.", tool="visual_inspection")],
            source_case_id="case_100",
        )
        w1_dup = Workflow(
            workflow_id="W2",
            title="Lung Nodule Localization",
            task_categories=["localization"],
            trigger_description="Locate nodular infiltrates in left vs right lung.",
            steps=[WorkflowStep(1, "Compare left and right lung zones.", tool="visual_inspection")],
            source_case_id="case_101",
        )
        self.assertIsNotNone(dedup_mem.add_workflow(w1))
        self.assertIsNone(dedup_mem.add_workflow(w1_dup))
        self.assertEqual(len(dedup_mem), 1)

        # Same-case exclusion should filter out W1 when querying for case_100
        res_excl = dedup_mem.retrieve_knn(
            question="Locate nodular infiltrates in left lung.",
            categories=["localization"],
            k=3,
            min_similarity=-1.0,
            exclude_case_id="case_100",
        )
        self.assertEqual(len(res_excl), 0)

        # Different case should still retrieve W1
        res_other = dedup_mem.retrieve_knn(
            question="Locate nodular infiltrates in left lung.",
            categories=["localization"],
            k=3,
            min_similarity=-1.0,
            exclude_case_id="case_200",
        )
        self.assertEqual(len(res_other), 1)

    def test_multipart_response_extraction(self):
        class FakePart:
            def __init__(self, text):
                self.text = text

        class FakeContent:
            def __init__(self, parts):
                self.parts = parts

        class FakeCandidate:
            def __init__(self, parts):
                self.content = FakeContent(parts)

        class FakeResp:
            def __init__(self, parts):
                self.candidates = [FakeCandidate(parts)]

            @property
            def text(self):
                raise ValueError("Multiple content parts are not supported.")

        resp = FakeResp([FakePart("Hello "), FakePart("world!\nAnswer: A")])
        self.assertEqual(extract_genai_response_text(resp), "Hello world!\nAnswer: A")

    def test_hindsight_category_gating_and_compaction(self):
        hs = HindsightMemoryStore(
            memory_dir=Path(self.tmp_dir.name) / "hs_db",
            embedder=self.embedder,
            dedup_threshold=0.95,
            max_rules=2,
            min_utility_retrievals=3,
            min_utility_rate=0.50,
        )
        r_proc = BeliefRule(
            rule_id="H1",
            rule_type="procedural",
            title="Lung Zone Opacity Check",
            trigger_description="When localizing lung opacity.",
            instruction="Inspect upper lobe first.",
            task_categories=["localization"],
            source_case_id="c1",
            confidence=0.80,
        )
        r_pit = BeliefRule(
            rule_id="H2",
            rule_type="pitfall",
            title="Rib & Pleural Cross-Check",
            trigger_description="When localizing pleural or rib abnormality.",
            instruction="Verify both costophrenic angles and posterior ribs.",
            task_categories=["localization"],
            source_case_id="c2",
            confidence=0.75,
        )
        r_bad = BeliefRule(
            rule_id="H3",
            rule_type="procedural",
            title="Bad Heuristic",
            trigger_description="General check.",
            instruction="Do something unhelpful.",
            task_categories=["classification"],
            source_case_id="c3",
            confidence=0.30,
            retrieval_count=4,
            helpful_count=1,
            harmful_count=3,
        )
        hs.add_rule(r_proc)
        hs.add_rule(r_pit)
        hs.add_rule(r_bad)

        # Pure localization should suppress procedural r_proc and return only pitfall r_pit
        loc_res = hs.retrieve_for_task(
            question="Where is the pleural abnormality located?",
            categories=["localization"],
            k=3,
            min_similarity=-1.0,
            exclude_case_id="c999",
            gate_localization=True,
        )
        self.assertEqual([r.rule_id for r, _ in loc_res], ["H2"])

        # Compaction should prune r_bad (helpful=1/4 < 0.50 and confidence < 0.35)
        stats = hs.compact_memory()
        self.assertEqual(stats["before"], 3)
        self.assertEqual(stats["after"], 2)
        self.assertNotIn("H3", hs.rule_map)

    def test_tool_governance_store(self):
        gov = ToolGovernanceStore(Path(self.tmp_dir.name) / "tool_gov.json")
        for _ in range(5):
            gov.record_tool_outcome(["chest_xray_classifier"], ["classification"], is_correct=True)
        for _ in range(5):
            gov.record_tool_outcome(["chest_xray_report_generator"], ["classification"], is_correct=False)

        prompt_txt = gov.format_governance_prompt(["classification"])
        self.assertIn("chest_xray_classifier`: **TRUSTED**", prompt_txt)
        self.assertIn("chest_xray_report_generator`: **AVOID**", prompt_txt)


if __name__ == "__main__":
    unittest.main()
