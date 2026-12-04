"""Development-only frozen-memory A/B/C/D pilot. No induction or gold feedback.

prepare needs only Python + Pillow. Live dependencies are loaded on demand.
An injected callable(request)->{text, usage} supports offline execution tests.
Artifacts are immutable inputs plus append-only requests/stages/contexts/predictions
JSONL journals. Interrupted requests without a response can be retried; completed
    responses are never silently skipped or regenerated. Invalid responses live
    in failed_stages.jsonl and require an explicit --retry-invalid to retry.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path, PureWindowsPath
import random
import re
import time
import uuid

from PIL import Image

CODE_VERSION = "verification-pilot-1"
PROMPT_VERSION = "observe-exact-clauses-1"
ARMS = ("A", "B", "C", "D")
DEFAULT_EMBEDDER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(json_bytes(value))
    temp.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"Invalid JSON: {path}") from exc


def records(path, key_fields):
    result = {}
    if not path.exists():
        return result
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("record must be object")
            key = tuple(str(value[k]) for k in key_fields)
            if any(not part for part in key):
                raise ValueError("empty identifier")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid JSONL record {path}:{number}") from exc
        if key in result:
            raise ValueError(f"duplicate record {path}:{number}: {key}")
        result[key] = value
    return result


def append_record(path, record):
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def fingerprint_record(record):
    content = {key: value for key, value in record.items() if key != "record_sha256"}
    return {**content, "record_sha256": digest(json_bytes(content))}


def check_record_fingerprint(record):
    if record.get("record_sha256") != fingerprint_record(record)["record_sha256"]:
        raise ValueError("Corrupt stage record fingerprint")


def parse_options(question):
    matches = list(re.finditer(r"(?m)^\s*([A-F])[).:]\s+", question))
    options = {}
    for index, match in enumerate(matches):
        letter = match.group(1)
        if letter in options:
            raise ValueError("duplicate answer option")
        end = matches[index + 1].start() if index + 1 < len(matches) else len(question)
        text = question[match.end():end].strip()
        if not text:
            raise ValueError("empty answer option")
        options[letter] = text
    if len(options) < 2 or list(options) != list("ABCDEF"[:len(options)]):
        raise ValueError("Expected contiguous exact answer options A-F")
    return options


def option_clauses(text):
    # Deterministic verbatim segments, so verification cannot quietly rewrite a
    # compound choice. The full untouched option is always present as well.
    return [part.strip() for part in re.split(r"\s+(?:and|but|whereas|while)\s+|;\s*", text)
            if part.strip()]


def extract_prediction(text, options):
    answers = re.findall(r"(?im)\bAnswer\s*:\s*([A-Z])\b", text)
    if not answers or len(set(answers)) != 1 or answers[-1] not in options:
        raise ValueError("Missing, ambiguous or out-of-range prediction/option")
    return answers[-1]


def induction_provenance(workflows, source_predictions):
    """Track ALL memory seen during induction, including undeclared parents."""
    predictions = {str(p["question_id"]): p for p in source_predictions}
    parents, unverified = {}, set()
    for workflow in workflows:
        ident = workflow.get("workflow_id")
        prediction = predictions.get(str(workflow.get("source_question_id", "")))
        refs = workflow.get("sub_workflows", [])
        if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
            refs = []
            unverified.add(ident)
        combined = list(refs)
        if (not prediction or prediction.get("is_correct") is not True
                or prediction.get("induced_workflow_id") != ident
                or str(prediction.get("case_id", "")) != str(workflow.get("source_case_id", ""))):
            unverified.add(ident)
        else:
            retrieved = prediction.get("retrieved_workflows")
            if not isinstance(retrieved, list):
                unverified.add(ident)
            else:
                for item in retrieved:
                    if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
                        unverified.add(ident)
                    else:
                        combined.append(item["id"])
        parents[ident] = list(dict.fromkeys(combined))
    return parents, unverified


def filter_workflows(workflows, permitted_cases, provenance_parents=None, unverified=None):
    lookup = {}
    for workflow in workflows:
        ident = workflow.get("workflow_id")
        if not isinstance(ident, str) or not ident or ident in lookup:
            raise ValueError("Missing or duplicate workflow ID")
        lookup[ident] = workflow
    decisions = {}

    def valid(ident, visiting):
        if ident in decisions:
            return decisions[ident]
        if ident in visiting or ident not in lookup:
            return False
        workflow = lookup[ident]
        case = str(workflow.get("source_case_id", "")).strip()
        refs = provenance_parents[ident] if provenance_parents is not None else workflow.get("sub_workflows", [])
        ok = case in permitted_cases and ident not in (unverified or set()) and isinstance(refs, list)
        if ok:
            ok = all(isinstance(ref, str) and valid(ref, visiting | {ident}) for ref in refs)
        decisions[ident] = ok
        return ok

    kept, rejected = [], []
    for ident, workflow in lookup.items():
        if valid(ident, set()):
            kept.append(workflow)
        else:
            rejected.append(ident)
    return kept, rejected


def image_path(data_dir, relative):
    if not isinstance(relative, str) or not relative:
        raise ValueError("Invalid image path")
    relative = relative.replace("\\", "/")
    candidate = Path(relative)
    if candidate.is_absolute() or PureWindowsPath(relative).drive or ".." in candidate.parts:
        raise ValueError(f"Unsafe image path: {relative}")
    path = (data_dir / candidate).resolve()
    if not path.is_relative_to(data_dir.resolve()):
        raise ValueError(f"Unsafe image path: {relative}")
    return path


def jpeg_image(path):
    with Image.open(path) as image:
        image.load()
        rgb = image.convert("RGB")
        output = io.BytesIO()
        rgb.save(output, format="JPEG", quality=90)
        return output.getvalue()


def figure_label(relative):
    name = Path(relative.replace("\\", "/")).stem
    match = re.search(r"(?i)fig(?:ure)?[_ -]?(\d+[a-z]?)", name)
    if not match:
        raise ValueError(f"Cannot determine exact figure label from image: {relative}")
    return "Figure " + match.group(1)


def row_images(row):
    value = row.get("images", [])
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        raise ValueError(f"No images for question {row.get('question_id')}")
    return value


def versions():
    return {"code": CODE_VERSION, "prompt": PROMPT_VERSION,
            "runner_sha256": digest(Path(__file__).read_bytes()),
            "workflow_schema_sha256": digest(Path(__file__).with_name("workflow_schema.py").read_bytes()),
            "embedder_sha256": digest(Path(__file__).with_name("embedder.py").read_bytes())}


def prepare(data_dir, workflows_json, output_dir, dev_cases=100, eval_cases=25, seed=42,
            model="gemini-3.5-flash-lite", provider="vertexai", vertex_project=None,
            vertex_location="global", temperature=0.2, top_k=3, min_sim=0.25,
            embedder="sentence-transformer", embedder_model=DEFAULT_EMBEDDER_MODEL, source_predictions=None):
    data_dir, workflows_json, output_dir = map(lambda p: Path(p).resolve(), (data_dir, workflows_json, output_dir))
    if not 0 < eval_cases < dev_cases or top_k < 0 or not math.isfinite(temperature) or not math.isfinite(min_sim):
        raise ValueError("Invalid split or retrieval/temperature settings")
    if provider not in ("gemini", "vertexai") or embedder not in ("hashing", "sentence-transformer"):
        raise ValueError("Invalid provider or embedder")
    metadata = data_dir / "metadata.jsonl"
    rows = list(records(metadata, ("question_id",)).values())
    all_cases = list(dict.fromkeys(str(row.get("case_id", "")).strip() for row in rows))
    if "" in all_cases or len(all_cases) < dev_cases:
        raise ValueError("Insufficient development cases or empty case ID")
    development = all_cases[:dev_cases]
    shuffled = development.copy()
    random.Random(seed).shuffle(shuffled)
    evaluation = shuffled[:eval_cases]
    source_cases = [case for case in development if case not in evaluation]
    selected = [row for row in rows if str(row["case_id"]) in evaluation]
    images = {}
    # Validate every development image, not just whichever cases were sampled.
    for row in rows:
        if str(row["case_id"]) not in development:
            continue
        options = parse_options(row["question"])
        if row.get("answer") not in options:
            raise ValueError("Invalid gold answer in development input")
        for relative in row_images(row):
            if relative not in images:
                path = image_path(data_dir, relative)
                images[relative] = {"sha256": digest(path.read_bytes()),
                                    "jpeg_sha256": digest(jpeg_image(path)), "figure": figure_label(relative)}
    workflows = read_json(workflows_json)
    if not isinstance(workflows, list):
        raise ValueError("Workflow bank must be a JSON array")
    if source_predictions is None and workflows:
        source_predictions = workflows_json.parent.parent / "predictions.jsonl"
    provenance_parents, unverified = {}, set()
    source_predictions_hash = None
    if workflows or source_predictions is not None:
        source_predictions = Path(source_predictions).resolve()
        if not source_predictions.is_file():
            raise ValueError("Nonempty bank requires induction provenance: pass --source-predictions from the original V1 run")
        source_records = list(records(source_predictions, ("question_id",)).values())
        provenance_parents, unverified = induction_provenance(workflows, source_records)
        source_predictions_hash = digest(source_predictions.read_bytes())
    filtered, rejected = filter_workflows(workflows, set(source_cases), provenance_parents, unverified)
    artifacts = {"evaluation_rows.json": digest(json_bytes(selected)),
                 "filtered_workflows.json": digest(json_bytes(filtered))}
    config = dict(data_dir=str(data_dir), workflows_json=str(workflows_json),
                  dev_cases=dev_cases, eval_cases=eval_cases, seed=seed, model=model, provider=provider,
                  vertex_project=vertex_project, vertex_location=vertex_location, temperature=temperature,
                  top_k=top_k, min_sim=min_sim, embedder=embedder, embedder_model=embedder_model,
                  source_predictions=str(source_predictions) if source_predictions is not None else None)
    manifest = dict(versions=versions(), config=config, development_case_ids=development,
                    evaluation_case_ids=evaluation, memory_source_case_ids=source_cases,
                    evaluation_question_ids=[str(row["question_id"]) for row in selected],
                    images=images, artifacts=artifacts, rejected_workflow_ids=rejected,
                    provenance_parents=provenance_parents, unverified_workflow_ids=sorted(unverified),
                    source_sha256={"metadata": digest(metadata.read_bytes()), "workflows": digest(workflows_json.read_bytes()),
                                   "source_predictions": source_predictions_hash})
    manifest["manifest_sha256"] = digest(json_bytes(manifest))
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError("incompatible prepare/resume manifest; choose a new output directory")
        load_pilot(output_dir)
        return manifest
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("Output directory contains data without a manifest")
    write_json(output_dir / "evaluation_rows.json", selected)
    write_json(output_dir / "filtered_workflows.json", filtered)
    write_json(manifest_path, manifest)
    return manifest


def load_pilot(output_dir):
    output_dir = Path(output_dir)
    manifest = read_json(output_dir / "manifest.json")
    fingerprinted = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != digest(json_bytes(fingerprinted)):
        raise ValueError("incompatible manifest fingerprint")
    if manifest["versions"] != versions():
        raise ValueError("incompatible code/prompt version; prepare a new pilot")
    for name, expected in manifest["artifacts"].items():
        if digest((output_dir / name).read_bytes()) != expected:
            raise ValueError(f"incompatible frozen artifact: {name}")
    data_dir = Path(manifest["config"]["data_dir"])
    for relative, expected in manifest["images"].items():
        path = image_path(data_dir, relative)
        if digest(path.read_bytes()) != expected["sha256"] or digest(jpeg_image(path)) != expected["jpeg_sha256"]:
            raise ValueError(f"incompatible image content: {relative}")
    rows = read_json(output_dir / "evaluation_rows.json")
    return manifest, rows, read_json(output_dir / "filtered_workflows.json")


def hashing_vector(text, dimension=384):
    # Same word unigram/bigram feature hash as embedder.HashingEmbedder, without
    # importing numpy in prepare or offline hashing runs.
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    result = [0.0] * dimension
    for feature in features:
        value = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        result[value % dimension] += 1.0 if ((value >> 63) & 1) == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in result)) or 1
    return [v / norm for v in result]


def categories(row):
    value = row.get("categories", [])
    return [s.strip() for s in value.split(",") if s.strip()] if isinstance(value, str) else value


class FrozenRetriever:
    """Exact cosine candidate retrieval with original V1 category bonus/format.

    Does not instantiate the mutable FAISS store or update source counters.
    """
    def __init__(self, workflows, config):
        from workflow_schema import Workflow
        self.workflows = [Workflow.from_dict(w) for w in workflows]
        self.lookup = {w.workflow_id: w for w in self.workflows}
        self.config = config
        self.embedder = None
        if config["embedder"] == "sentence-transformer" and self.workflows:
            from embedder import create_embedder
            self.embedder = create_embedder("sentence-transformer", model_name=config["embedder_model"])
        self.vectors = self.embed([w.to_embedding_text() for w in self.workflows])

    def embed(self, texts):
        return self.embedder.embed_texts(texts).tolist() if self.embedder else [hashing_vector(t) for t in texts]

    def retrieve(self, row):
        if not self.workflows or self.config["top_k"] == 0:
            record = {"question_id": str(row["question_id"]), "context": "", "retrieved": []}
            return {**record, "sha256": digest(json_bytes(record))}
        cats = categories(row)
        stem = re.split(r"(?m)^\s*[A-F][).:]\s+", row["question"])[0]
        stem = " ".join(line.strip() for line in stem.splitlines() if line.strip())
        query = f"Categories: {', '.join(cats) if cats else 'general'} | Clinical Question: {stem}"
        vector = self.embed([query])[0]
        similarities = [sum(a * b for a, b in zip(vector, candidate)) for candidate in self.vectors]
        limit = min(len(self.workflows), max(self.config["top_k"] * 5, self.config["top_k"] + 10))
        candidates = sorted(range(len(similarities)), key=lambda i: (-similarities[i], i))[:limit]
        scored = []
        cat_set = {c.lower() for c in cats}
        for index in candidates:
            score = similarities[index]
            if score < self.config["min_sim"]:
                continue
            wf = self.workflows[index]
            wf_cats = {c.strip().lower() for c in wf.task_categories}
            union = cat_set | wf_cats
            if cat_set and union:
                score += 0.05 * len(cat_set & wf_cats) / len(union)
            scored.append((wf, score))
        scored.sort(key=lambda item: -item[1])
        top = scored[:self.config["top_k"]]
        blocks = ["=== RETRIEVED RADIOLOGY WORKFLOW MEMORY (from past solved cases) ===",
                  "Use these proven workflows as procedural guidance. Adapt them to the current radiograph(s) and verify all findings directly."]
        blocks += [w.format_for_prompt(workflow_lookup=self.lookup, similarity_score=s, max_depth=1) for w, s in top]
        blocks.append("=== END OF RETRIEVED WORKFLOW MEMORY ===")
        record = {"question_id": str(row["question_id"]), "context": "\n\n".join(blocks) if top else "",
                  "retrieved": [{"workflow_id": w.workflow_id, "similarity": s} for w, s in top]}
        return {**record, "sha256": digest(json_bytes(record))}


OBSERVATION_SCHEMA = {"type": "object", "required": ["observations"], "properties": {
    "observations": {"type": "array", "items": {"type": "object", "required": ["figure", "findings", "uncertainties"],
        "properties": {"figure": {"type": "string"}, "findings": {"type": "array", "items": {"type": "string"}},
                       "uncertainties": {"type": "array", "items": {"type": "string"}}}}}}}
VERIFY_SCHEMA = {"type": "object", "required": ["options", "final_prediction"], "properties": {
    "final_prediction": {"type": "string"}, "options": {"type": "array", "items": {"type": "object",
        "required": ["letter", "text", "clauses"], "properties": {"letter": {"type": "string"}, "text": {"type": "string"},
        "clauses": {"type": "array", "items": {"type": "object", "required": ["text", "status", "evidence"],
            "properties": {"text": {"type": "string"}, "status": {"type": "string", "enum": ["supported", "contradicted", "uncertain"]},
                           "evidence": {"type": "string"}}}}}}}}}


def validate_response(stage, text, row, image_info):
    options = parse_options(row["question"])
    if stage in ("solve", "draft"):
        return {"prediction": extract_prediction(text, options)}
    try:
        value = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Malformed {stage} JSON response") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Malformed {stage} response object")
    if stage == "observe":
        observations = value.get("observations")
        if not isinstance(observations, list) or len(observations) != len(image_info):
            raise ValueError("Observation must cover every figure exactly once")
        for observation, info in zip(observations, image_info):
            if not isinstance(observation, dict) or observation.get("figure") != info["figure"]:
                raise ValueError("Observation figure label mismatch")
            for name in ("findings", "uncertainties"):
                if not isinstance(observation.get(name), list) or any(not isinstance(s, str) or not s.strip() for s in observation[name]):
                    raise ValueError("Malformed observation findings/uncertainties")
        return value
    returned = value.get("options")
    if not isinstance(returned, list) or len(returned) != len(options):
        raise ValueError("Verification must include every exact option")
    for actual, (letter, original) in zip(returned, options.items()):
        if not isinstance(actual, dict) or actual.get("letter") != letter or actual.get("text") != original:
            raise ValueError("Verification option text/letter rewritten")
        clauses = actual.get("clauses")
        expected = option_clauses(original)
        if not isinstance(clauses, list) or len(clauses) != len(expected):
            raise ValueError("Verification option clauses missing")
        for clause, original_clause in zip(clauses, expected):
            if not isinstance(clause, dict) or clause.get("text") != original_clause:
                raise ValueError("Verification option clause rewritten")
            if clause.get("status") not in ("supported", "contradicted", "uncertain") or not isinstance(clause.get("evidence"), str) or not clause["evidence"].strip():
                raise ValueError("Invalid clause status/evidence")
    if value.get("final_prediction") not in options:
        raise ValueError("Invalid final prediction option")
    return value


def make_request(manifest, row, arm, stage, completed, context):
    images = [{"path": relative, **manifest["images"][relative]} for relative in row_images(row)]
    base = ("You are an expert thoracic radiologist.\nGiven the clinical case and thoracic radiographs, answer this multiple choice question.\n\n"
            + row["question"] + "\n\nAnalyze the imaging carefully. State concise clinical reasoning, then conclude with 'Answer: X'.")
    schema = None
    if stage == "solve":
        prompt = (context + "\n\n" if context and arm == "B" else "") + base
    elif stage == "observe":
        # Independent observation has no question, options, memory or draft.
        prompt = ("Inspect each labeled radiograph independently. Return only JSON with observations in image order: "
                  '{"observations":[{"figure":"exact supplied label","findings":["visible finding"],"uncertainties":["limitation"]}]}. '
                  "Describe direct visible anatomy, distribution, laterality and uncertainty. Do not diagnose from answer choices.")
        schema = OBSERVATION_SCHEMA
    elif stage == "draft":
        observation = completed[(arm, str(row["question_id"]), "observe")]["parsed"]
        prompt = ((context + "\n\n") if context and arm == "D" else "") + base + "\nIndependent image observations:\n" + json.dumps(observation)
    else:
        qid = str(row["question_id"])
        observation = completed[(arm, qid, "observe")]["parsed"]
        draft = completed[(arm, qid, "draft")]["response"]
        template = [{"letter": letter, "text": text, "clauses": [{"text": clause, "status": "supported|contradicted|uncertain", "evidence": "brief image/clinical evidence"} for clause in option_clauses(text)]} for letter, text in parse_options(row["question"]).items()]
        prompt = ("Check the draft against the radiographs, independent observations and EVERY exact answer option clause. "
                  "Clinical inference must be distinguished from direct visibility. Mark unsupported/unresolvable evidence uncertain. "
                  "A compound option requires all clauses to hold. Select the best exact option; retain or change the draft only when the evidence warrants it. "
                  "Return ONLY JSON {\"options\": <completed template>, \"final_prediction\": <letter>}. "
                  "Copy every letter, option text and clause text verbatim; set each status to supported, contradicted or uncertain and supply concise evidence.\n"
                  + row["question"] + "\nExact template:\n" + json.dumps(template)
                  + "\nIndependent observations:\n" + json.dumps(observation) + "\nDraft:\n" + draft)
        schema = VERIFY_SCHEMA
    return {"arm": arm, "question_id": str(row["question_id"]), "stage": stage, "prompt": prompt,
            "images": images, "model": manifest["config"]["model"], "temperature": manifest["config"]["temperature"], "response_schema": schema}


class GenAIClient:
    def __init__(self, config):
        from google import genai
        from google.genai import types
        self.types = types
        self.data_dir = Path(config["data_dir"])
        # One logical call has one HTTP attempt; budgeted retries are explicit.
        http_options = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
        if config["provider"] == "vertexai":
            project = config["vertex_project"] or os.getenv("GOOGLE_CLOUD_PROJECT")
            if not project:
                raise ValueError("Vertex project required")
            self.client = genai.Client(vertexai=True, project=project, location=config["vertex_location"], http_options=http_options)
        else:
            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not key:
                raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY required")
            self.client = genai.Client(api_key=key.split(",")[0].strip(), http_options=http_options)

    def __call__(self, request):
        contents = [request["prompt"]]
        for image in request["images"]:
            contents += [image["figure"], self.types.Part.from_bytes(data=jpeg_image(image_path(self.data_dir, image["path"])), mime_type="image/jpeg")]
        config = {"temperature": request["temperature"], "candidate_count": 1}
        if "automatic_continuation" in self.types.GenerateContentConfig.model_fields:
            config["automatic_continuation"] = False
        if request["response_schema"]:
            config.update(response_mime_type="application/json", response_json_schema=request["response_schema"])
        response = self.client.models.generate_content(model=request["model"], contents=contents,
                    config=self.types.GenerateContentConfig(**config))
        usage = getattr(response, "usage_metadata", None)
        usage = usage.model_dump(mode="json") if usage is not None else {}
        return {"text": response.text or "", "usage": usage,
                "model_version": getattr(response, "model_version", None),
                "response_id": getattr(response, "response_id", None)}


def sum_usage(stages):
    totals = {}
    for stage in stages:
        for name, value in stage.get("usage", {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[name] = totals.get(name, 0) + value
    return totals


def prediction_record(row, arm, completed, failures=()):
    qid = str(row["question_id"])
    sequence = ("solve",) if arm in "AB" else ("observe", "draft", "verify")
    stages = [completed[(arm, qid, stage)] for stage in sequence]
    final = stages[-1]["parsed"]
    prediction = final.get("prediction", final.get("final_prediction"))
    draft = completed[(arm, qid, "draft")]["parsed"]["prediction"] if arm in "CD" else None
    flags = [{"letter": option["letter"], "clause": clause["text"]}
             for option in final.get("options", []) for clause in option["clauses"] if clause["status"] == "contradicted"]
    selected_clauses = next((option["clauses"] for option in final.get("options", []) if option["letter"] == prediction), [])
    attempts = stages + [failure for failure in failures if failure["arm"] == arm and failure["question_id"] == qid]
    return {"arm": arm, "question_id": qid, "case_id": str(row["case_id"]),
            "prediction": prediction, "gold_answer": row["answer"], "correct": prediction == row["answer"],
            "draft_prediction": draft, "changed_by_verifier": draft is not None and draft != prediction,
            "contradiction_count": len(flags), "contradiction_flags": flags,
            "selected_option_contradiction_count": sum(c["status"] == "contradicted" for c in selected_clauses),
            "selected_option_uncertain_count": sum(c["status"] == "uncertain" for c in selected_clauses),
            "calls": len(attempts), "elapsed_seconds": sum(s["elapsed_seconds"] for s in attempts), "usage": sum_usage(attempts)}


def audit_journals(output_dir, manifest, rows, workflows):
    """Fail closed on partial/corrupt journals before spending or reporting."""
    by_id = {str(row["question_id"]): row for row in rows}
    completed = records(output_dir / "stages.jsonl", ("arm", "question_id", "stage"))
    requests = records(output_dir / "requests.jsonl", ("arm", "question_id", "stage"))
    predictions = records(output_dir / "predictions.jsonl", ("arm", "question_id"))
    contexts = records(output_dir / "contexts.jsonl", ("question_id",))
    failures = records(output_dir / "failed_stages.jsonl", ("attempt_id",))
    for record in list(completed.values()) + list(failures.values()):
        check_record_fingerprint(record)
    workflow_ids = {w["workflow_id"] for w in workflows}
    for (qid,), context in contexts.items():
        content = {key: value for key, value in context.items() if key != "sha256"}
        if qid not in by_id or context.get("sha256") != digest(json_bytes(content)):
            raise ValueError("Corrupt frozen context fingerprint/identifier")
        if not isinstance(context.get("context"), str) or not isinstance(context.get("retrieved"), list):
            raise ValueError("Malformed frozen context")
        identifiers = []
        for retrieved in context["retrieved"]:
            if not isinstance(retrieved, dict) or retrieved.get("workflow_id") not in workflow_ids or not isinstance(retrieved.get("similarity"), (int, float)) or not math.isfinite(retrieved["similarity"]):
                raise ValueError("Corrupt retrieved workflow")
            identifiers.append(retrieved["workflow_id"])
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Duplicate retrieved workflow")
    # Validate responses first; request construction then checks dependencies.
    for key, record in completed.items():
        arm, qid, stage = key
        if arm not in ARMS or qid not in by_id or stage not in (("solve",) if arm in "AB" else ("observe", "draft", "verify")):
            raise ValueError("Invalid stage journal identifier")
        if key not in requests:
            raise ValueError("Stage without matching persisted request")
        if any(record.get(field) != value for field, value in requests[key].items()):
            raise ValueError("Stage disagrees with persisted request")
        if not isinstance(record.get("response"), str) or not isinstance(record.get("usage"), dict) or not isinstance(record.get("elapsed_seconds"), (int, float)) or not math.isfinite(record["elapsed_seconds"]) or record["elapsed_seconds"] < 0:
            raise ValueError("Malformed stage response/usage/latency")
        parsed = validate_response(stage, record["response"], by_id[qid], record["images"])
        if parsed != record.get("parsed"):
            raise ValueError("Stage parsed response mismatch")
    for key, request in requests.items():
        arm, qid, stage = key
        if arm not in ARMS or qid not in by_id or stage not in (("solve",) if arm in "AB" else ("observe", "draft", "verify")):
            raise ValueError("Invalid request journal identifier")
        if arm in "BD" and (qid,) not in contexts:
            raise ValueError("Missing frozen memory context for request")
        try:
            expected = make_request(manifest, by_id[qid], arm, stage, completed, contexts.get((qid,), {}).get("context", ""))
        except KeyError as exc:
            raise ValueError("Stage request missing prerequisite response") from exc
        if request != expected:
            raise ValueError("incompatible persisted request/context")
    for failure in failures.values():
        key = (failure.get("arm"), failure.get("question_id"), failure.get("stage"))
        if key not in requests or any(failure.get(field) != value for field, value in requests[key].items()):
            raise ValueError("Failed stage without matching persisted request")
        if (not isinstance(failure.get("response"), str) or not isinstance(failure.get("usage"), dict)
                or not isinstance(failure.get("error"), str) or not failure["error"]
                or not isinstance(failure.get("elapsed_seconds"), (int, float))
                or not math.isfinite(failure["elapsed_seconds"]) or failure["elapsed_seconds"] < 0):
            raise ValueError("Malformed failed stage audit")
    for (arm, qid), record in predictions.items():
        if arm not in ARMS or qid not in by_id:
            raise ValueError("Invalid prediction journal identifier")
        try:
            expected = prediction_record(by_id[qid], arm, completed, failures.values())
        except KeyError as exc:
            raise ValueError("Prediction without completed stages") from exc
        if record != expected:
            raise ValueError("Prediction disagrees with persisted stage/scoring record")
    return completed, requests, predictions, contexts, failures


def run(output_dir, arms=ARMS, max_questions=None, max_calls=None, client=None, retry_invalid=False):
    output_dir = Path(output_dir)
    if not arms or len(set(arms)) != len(arms) or any(arm not in ARMS for arm in arms):
        raise ValueError("Invalid or duplicate arms")
    if (max_questions is not None and max_questions < 1) or (max_calls is not None and max_calls < 0):
        raise ValueError("Invalid invocation bounds")
    manifest, rows, workflows = load_pilot(output_dir)
    completed, requests, predictions, contexts, failures = audit_journals(output_dir, manifest, rows, workflows)
    rows = rows[:max_questions] if max_questions is not None else rows
    selected_ids = {str(row["question_id"]) for row in rows}
    pending_failures = [(failure["arm"], failure["question_id"], failure["stage"]) for failure in failures.values()
                        if failure["arm"] in arms and failure["question_id"] in selected_ids
                        and (failure["arm"], failure["question_id"], failure["stage"]) not in completed]
    if pending_failures and not retry_invalid:
        raise ValueError("Previous failed/invalid stage retained in failed_stages.jsonl; inspect it, then explicitly pass --retry-invalid to retry unfinished stages")
    retriever = None
    calls = 0
    for arm in arms:
        print(f"\n=== Running Arm {arm} ({len(rows)} questions) ===", flush=True)
        for q_idx, row in enumerate(rows, 1):
            qid = str(row["question_id"])
            if (arm, qid) in predictions:
                continue
            if arm in "BD" and (qid,) not in contexts:
                retriever = retriever or FrozenRetriever(workflows, manifest["config"])
                context_record = retriever.retrieve(row)
                append_record(output_dir / "contexts.jsonl", context_record)
                contexts[(qid,)] = context_record
            context = contexts.get((qid,), {}).get("context", "")
            sequence = ("solve",) if arm in "AB" else ("observe", "draft", "verify")
            for stage in sequence:
                key = (arm, qid, stage)
                if key in completed:
                    continue
                if max_calls is not None and calls >= max_calls:
                    return analyze(output_dir)
                print(f"[{arm}] Q {q_idx}/{len(rows)} ({qid}) stage={stage}...", end=" ", flush=True)
                request = make_request(manifest, row, arm, stage, completed, context)
                if key in requests:
                    if requests[key] != request:
                        raise ValueError("incompatible resumed request/context")
                else:
                    append_record(output_dir / "requests.jsonl", request)
                    requests[key] = request
                if client is None:
                    client = GenAIClient(manifest["config"])
                started = time.perf_counter()
                try:
                    response = client(request)
                except Exception as exc:
                    print(f"ERROR ({type(exc).__name__})", flush=True)
                    failure = {**request, "attempt_id": uuid.uuid4().hex, "response": "", "usage": {},
                               "elapsed_seconds": time.perf_counter() - started,
                               "error": f"Provider call failed: {type(exc).__name__}"}
                    append_record(output_dir / "failed_stages.jsonl", fingerprint_record(failure))
                    raise
                elapsed = time.perf_counter() - started
                calls += 1
                record = {**request, "response": response.get("text"), "usage": response.get("usage", {}), "elapsed_seconds": elapsed}
                for name in ("model_version", "response_id"):
                    if response.get(name) is not None:
                        record[name] = response[name]
                try:
                    record["parsed"] = validate_response(stage, record["response"], row, request["images"])
                except ValueError as exc:
                    print(f"INVALID ({exc})", flush=True)
                    record.update(error=str(exc), attempt_id=uuid.uuid4().hex)
                    append_record(output_dir / "failed_stages.jsonl", fingerprint_record(record))
                    raise ValueError(f"{exc}; response saved in failed_stages.jsonl. Inspect and pass --retry-invalid for explicit retry.") from exc
                print(f"ok ({elapsed:.1f}s)", flush=True)
                record = fingerprint_record(record)
                append_record(output_dir / "stages.jsonl", record)
                completed[key] = record
            record = prediction_record(row, arm, completed, failures.values())
            append_record(output_dir / "predictions.jsonl", record)
            predictions[(arm, qid)] = record
            print(f"  => [{arm}] {qid} pred={record['prediction']} gold={record['gold_answer']} correct={record['correct']}", flush=True)
    return analyze(output_dir)


def analyze(output_dir):
    output_dir = Path(output_dir)
    manifest, rows, workflows = load_pilot(output_dir)
    stages, _, predictions, _, failures = audit_journals(output_dir, manifest, rows, workflows)
    expected = {str(row["question_id"]) for row in rows}
    gold = {str(row["question_id"]): row["answer"] for row in rows}
    by_arm = {arm: {} for arm in ARMS}
    for (arm, qid), record in predictions.items():
        if arm not in ARMS or qid not in expected or record.get("prediction") not in parse_options(next(row["question"] for row in rows if str(row["question_id"]) == qid)):
            raise ValueError("Invalid prediction journal identifier/option")
        if record.get("correct") != (record["prediction"] == gold[qid]) or record.get("gold_answer") != gold[qid]:
            raise ValueError("Corrupt prediction scoring record")
        by_arm[arm][qid] = record
    summary = {"development_only": True, "expected_questions_per_arm": len(expected), "arms": {}, "comparisons_vs_A": {}}
    for arm, values in by_arm.items():
        records_list = list(values.values())
        arm_stages = [s for (a, _, _), s in stages.items() if a == arm]
        arm_failures = [failure for failure in failures.values() if failure["arm"] == arm]
        attempts = arm_stages + arm_failures
        correct = sum(r["correct"] for r in records_list)
        drafts = [r for r in records_list if r.get("draft_prediction") is not None]
        summary["arms"][arm] = {"completed": len(values), "expected": len(expected), "complete": set(values) == expected,
            "missing_question_ids": sorted(expected - set(values)), "correct": correct,
            "accuracy": correct / len(values) if values else None,
            "calls": len(attempts), "successful_calls": len(arm_stages), "failed_calls": len(arm_failures),
            "elapsed_seconds": sum(s["elapsed_seconds"] for s in attempts), "usage": sum_usage(attempts),
            "draft_correct": sum(r["draft_prediction"] == gold[r["question_id"]] for r in drafts),
            "verifier_changed": sum(r["changed_by_verifier"] for r in records_list),
            "draft_wrong_final_right": sum(r["draft_prediction"] != gold[r["question_id"]] and r["correct"] for r in drafts),
            "draft_right_final_wrong": sum(r["draft_prediction"] == gold[r["question_id"]] and not r["correct"] for r in drafts),
            "contradiction_count": sum(r["contradiction_count"] for r in records_list),
            "selected_option_contradiction_count": sum(r["selected_option_contradiction_count"] for r in records_list),
            "selected_option_uncertain_count": sum(r["selected_option_uncertain_count"] for r in records_list)}
    summary["comparisons"] = {}
    for arm, baseline in [("B", "A"), ("C", "A"), ("D", "A"), ("D", "B"), ("D", "C")]:
        comparison = paired_comparison(by_arm[baseline], by_arm[arm])
        summary["comparisons"][f"{arm}_vs_{baseline}"] = comparison
        if baseline == "A":
            summary["comparisons_vs_A"][arm] = comparison
    write_json(output_dir / "summary.json", summary)
    return summary


def paired_comparison(baseline, arm):
    common = sorted(set(baseline) & set(arm))
    baseline_correct = sum(baseline[qid]["correct"] for qid in common)
    arm_correct = sum(arm[qid]["correct"] for qid in common)
    return {"denominator": len(common), "common_question_ids": common,
            "baseline_correct": baseline_correct, "arm_correct": arm_correct,
            "accuracy_delta": (arm_correct - baseline_correct) / len(common) if common else None,
            "fixed": sum(not baseline[qid]["correct"] and arm[qid]["correct"] for qid in common),
            "regressed": sum(baseline[qid]["correct"] and not arm[qid]["correct"] for qid in common),
            "unpaired_baseline": len(baseline) - len(common), "unpaired_arm": len(arm) - len(common)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Offline immutable split/memory/image preflight")
    for name in ("data-dir", "workflows-json", "output-dir"):
        prep.add_argument("--" + name, required=True)
    prep.add_argument("--dev-cases", type=int, default=100)
    prep.add_argument("--eval-cases", type=int, default=25)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--model", default="gemini-3.5-flash-lite")
    prep.add_argument("--provider", choices=["vertexai", "gemini"], default="vertexai")
    prep.add_argument("--vertex-project")
    prep.add_argument("--vertex-location", default="global")
    prep.add_argument("--temperature", type=float, default=0.2)
    prep.add_argument("--top-k", type=int, default=3)
    prep.add_argument("--min-sim", type=float, default=0.25)
    prep.add_argument("--embedder", choices=["sentence-transformer", "hashing"], default="sentence-transformer")
    prep.add_argument("--embedder-model", default=DEFAULT_EMBEDDER_MODEL)
    prep.add_argument("--source-predictions", help="Original V1 predictions.jsonl induction provenance; autodiscovered beside memory_db")
    live = sub.add_parser("run", help="Paid inference, resumable and bounded per invocation")
    live.add_argument("--output-dir", required=True)
    live.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    live.add_argument("--max-questions", type=int)
    live.add_argument("--max-calls", type=int)
    live.add_argument("--retry-invalid", action="store_true", help="Explicitly retry failed unfinished stages; preserve all failure audit records")
    report = sub.add_parser("analyze", help="Offline complete/incomplete and paired comparisons")
    report.add_argument("--output-dir", required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    result = {"prepare": prepare, "run": run, "analyze": analyze}[command](**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
