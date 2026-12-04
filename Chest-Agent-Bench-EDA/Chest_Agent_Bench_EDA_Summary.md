# ChestAgentBench — Exploratory Data Analysis (EDA) Summary & Comprehensive EDA Guide

> **Dataset:** `wanglab/chest-agent-bench` (Hugging Face) — introduced in **MedRAX** (*Medical Reasoning Agent for Chest X-ray*, ICML 2025)  
> **Source Clinical Cases:** Peer-reviewed thoracic radiology case reports from [Eurorad](https://www.eurorad.org/)  
> **Workspace Path:** `C:\Users\LENOVO\Desktop\THESIS\Chest-Agent-Bench-EDA`  
> **Notebook Analyzed:** `C:\Users\LENOVO\Desktop\Chest_Agent_Bench_EDA.ipynb`

---

## Part I: Key Findings from the ChestAgentBench Dataset

### 1. Executive Summary & High-Level Dataset Scale

**ChestAgentBench** is a multimodal Medical Visual Question Answering (Med-VQA) benchmark designed to evaluate complex clinical reasoning across single and multiple chest radiographs/thoracic imaging figures.

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Total Questions (Rows)** | **2,500** | Stored in `data/raw/metadata.jsonl` (4.67 MB, 11 columns) |
| **Unique Question IDs (`question_id`)** | **2,500** *(2,491 if parsed as int64)* | 100% unique as strings; see [Section 2.2](#22-critical-technical-finding-id-precision-loss-in-pandas) on `int64`/`float64` precision loss |
| **Unique Clinical Cases (`case_id`)** | **609** | Sourced from Eurorad case reports |
| **Questions per Clinical Case** | **4.11 ± 0.77** | Min: 2, Median: 4, IQR: 4–5, Max: 5 |
| **Total Image References** | **4,629** | Sum of image paths referenced across all 2,500 questions |
| **Unique Image Files** | **1,346** | All `.jpg` format (`figures/<case_id>/figure_*.jpg`), packaged in `figures.zip` |
| **Images per Question** | **1.85 ± 1.21** | Min: 0 *(1 anomaly)*, Median: 2, IQR: 1–2, Max: 12 |
| **Images per Clinical Case** | **2.21 ± 1.69** | Min: 1, Median: 2, IQR: 1–3, Max: 13 |
| **Missing (`null` / `NaN`) Cells** | **0 (0.00%)** | No `null` values in any of the 11 columns (though 1 row has an empty image list `[]`) |
| **Exact Duplicate Question Texts** | **0 (0.00%)** | All 2,500 question strings are distinct |

---

### 2. Schema, Data Dictionary, & Technical Audit of the Notebook

#### 2.1 Dataset Schema (11 Columns)

| Column | Raw JSON Type | Pandas Default Type | Missing | Description & Structural Behavior |
| :--- | :--- | :--- | :--- | :--- |
| `images` | `list[str]` | `object` | 0.00% | Relative file paths to case figures (e.g., `['figures/11583/figure_1.jpg']`). |
| `image_source_urls` | `list[str]` | `object` | 0.00% | Direct Eurorad image URLs; length strictly matches `images` (`0` mismatches). |
| `question` | `str` | `object` | 0.00% | Full multiple-choice question text (clinical stem + options `A)` through `E)`/`F)`). |
| `answer` | `str` | `object` | 0.00% | Ground-truth single-letter option (`A`, `B`, `C`, `D`, `E`, or `F`). |
| `explanation` | `str` | `object` | 0.00% | Detailed clinical rationale explaining why the correct answer holds and distractors fail. |
| `case_id` | `str` | `int64` | 0.00% | Eurorad clinical case identifier (609 unique cases). |
| `question_id` | `str` | `int64` *(unsafe)* | 0.00% | Composite identifier `<case_id>_<id>` (e.g., `'11583_8353800736256'`). **Must be loaded as `str`.** |
| `full_question_id` | `str` | `float64` *(unsafe)* | 0.00% | Composite identifier `<case_id>_<case_id>_<id>`. **Must be loaded as `str`.** |
| `type` | `str` | `object` | 0.00% | Constant value `"multiple choice (A/B/C/D/E/F)"` across all 2,500 rows. |
| `categories` | `str` | `object` | 0.00% | Comma-separated list of 4 clinical competencies assigned to the question. |
| `sections` | `str` | `object` | 0.00% | Constant value `"history,image_finding,discussion,differential_diagnosis,diagnosis,figures"` across all 2,500 rows. |

#### 2.2 Critical Technical Finding: ID Precision Loss in `pandas`
In `Chest_Agent_Bench_EDA.ipynb` (Part 3 & Part 9), the notebook reported **2,491 unique question IDs** and **9 duplicate question IDs**. A direct inspection of the raw JSON lines reveals that **there are 0 duplicate `question_id` values in the raw dataset (all 2,500 are 100% unique)**:
* **Root Cause:** In `metadata.jsonl`, `question_id` is stored as a string with an underscore separator, such as `"11988_8353800664599"` and `"11988_8353800664593"`. When `pd.read_json(metadata_path, lines=True)` runs with default type inference, Python parses the underscore as a numeric literal separator (`119888353800664599`) and casts it via 64-bit float/int. Because 18-digit integers exceed IEEE 754 `float64` 53-bit mantissa precision ($2^{53} \approx 9.007 \times 10^{15}$), both IDs round to `119888353800664592`! Similarly, `full_question_id` collapses from 2,500 unique strings down to 936 `float64` values (`1.158312e+22`).
* **Impact on Evaluation (Part 11):** Merging model predictions with ground truth on `question_id` without string typing (`pd.merge(preds, ground_truth_df, on='question_id')`) creates a many-to-many join on those 9 colliding ID pairs (turning 18 questions into 36 rows) and skews accuracy.
* **Required Fix:** Always load `metadata.jsonl` with explicit string types for IDs:
  ```python
  df = pd.read_json(
      metadata_path,
      lines=True,
      dtype={"case_id": str, "question_id": str, "full_question_id": str}
  )
  ```

#### 2.3 Notebook Execution Order Note
In `Chest_Agent_Bench_EDA.ipynb`, the cells for **Parts 11, 12, 13, and 14** (located at the top of the file) were executed at `execution_count` 12–14 *before* **Parts 6, 7, 8, 9, and 10**. Consequently, when `shutil.make_archive` ran in Part 14, the zip archive only included outputs from Parts 0–5 and 12–13. All missing figures (`competency_distribution.png`, `image_reuse_distribution.png`, `published_overall_accuracy.png`) and tables (`category_distribution.csv`, `image_statistics.csv`, `quality_issues.csv`, `published_benchmarks.csv`) have now been extracted and saved into `outputs/figures/` and `outputs/tables/`.

---

### 3. Answer Distribution & Shortcut Biases (Critical for Modeling)

#### 3.1 Severe Positional Bias (Options B & C Dominance)
For a 6-choice VQA benchmark (`A`–`F`), a uniform distribution would assign **16.67% (~417 questions)** to each option. Instead, ChestAgentBench exhibits strong positional concentration in the middle-top choices:

| Answer Option | Count | Percentage (%) | Deviation from Uniform (16.67%) |
| :---: | ---: | ---: | ---: |
| **A** | 267 | 10.68% | -5.99% |
| **B** | **1,081** | **43.24%** | **+26.57%** |
| **C** | **743** | **29.72%** | **+13.05%** |
| **D** | 255 | 10.20% | -6.47% |
| **E** | 91 | 3.64% | -13.03% |
| **F** | 63 | 2.52% | -14.15% |
| **Total** | **2,500** | **100.00%** | **B + C = 72.96% (1,824 questions)** |

* **Finding:** Options **B and C alone account for 72.96%** of all ground-truth answers, whereas **E and F combined account for only 6.16%**.
* **5-Option vs. 6-Option Discrepancy:** Although `type` is uniformly labeled `"multiple choice (A/B/C/D/E/F)"`, parsing the question text shows that **40 questions (1.60%) only contain 5 options (`A`–`E`)** and omit option `F` (2,460 questions have all 6 options `A`–`F`).

#### 3.2 Newly Uncovered Option-Length Bias (Verbosity Shortcut)
Beyond positional bias, parsing the individual choice texts (`A)` through `F)`) reveals a substantial **length/verbosity bias** typical of LLM-generated multiple-choice benchmarks:
* **Mean Word Count of Correct Option:** **16.29 words**
* **Mean Word Count of Distractor Options:** **13.15 words** *(correct answers are ~23.9% longer on average)*
* **"Strictly Longest Option" Heuristic Accuracy:** In **44.36% of questions (1,109 / 2,500)**, the single longest option by word count is the correct answer (compared to the uniform random expectation of **16.67%** — **2.66× higher than chance**).
* **Thesis Implication:** Randomizing option order (shuffling `A`–`F`) eliminates positional bias (`B`/`C` guessing), **but does not eliminate option-length bias**. A blind heuristic that simply selects the longest choice achieves **44.36% accuracy** without looking at the chest X-ray or clinical question—outperforming published baselines such as LLaVA-Med (28.7%) and CheXagent (39.5%). Your thesis evaluation should report a **blind/text-only baseline** and **length-heuristic baseline** alongside VLM results.

---

### 4. Clinical Cases & Medical Image Structure

#### 4.1 Questions per Clinical Case
The 2,500 questions are grouped into **609 unique Eurorad cases** (`case_id`), with **2 to 5 questions per case** (mean **4.11**, median **4**):
* **2 questions:** 1 case (0.16%)
* **3 questions:** 147 cases (24.14%)
* **4 questions:** 248 cases (40.72%)
* **5 questions:** 213 cases (34.98%)

#### 4.2 Single-Image vs. Multi-Image Questions & The Zero-Image Anomaly
Across the 2,500 questions, `num_images` averages **1.85 ± 1.21** (median 2):

| Images Referenced (`num_images`) | Question Count | Percentage (%) | Category |
| :---: | ---: | ---: | :--- |
| **0 images** | **1** | **0.04%** | **Data Anomaly** (`question_id = 548_8353802131072`) |
| **1 image** | **1,230** | **49.20%** | Single-image VQA |
| **2 images** | **824** | **32.96%** | Multi-image VQA (pair) |
| **3 images** | **222** | **8.88%** | Multi-image VQA (3 views/series) |
| **4 images** | **128** | **5.12%** | Multi-image VQA (4 views/series) |
| **5–12 images** | **95** | **3.80%** | High-multiplicity VQA (max 12 images) |

* **Zero-Image Anomaly (`case_id = 548`):** Row index `1895` (`question_id = "548_8353802131072"`) asks about *"the chest X-ray of a 47-year-old female patient who fell from a 20-meter bridge"*, but its `images` and `image_source_urls` lists are empty (`[]`). Inspection of the other two questions in `case_id = 548` (`548_8353802196275` and `548_8353802023456`) shows they both reference `['figures/548/figure_1a.jpg', 'figures/548/figure_1b.jpg']`. Because question `548_8353802131072` did not explicitly write `"Figure 1a"` or `"Figure 1b"` in the stem, the dataset construction script failed to link the case images. This can be repaired in preprocessing by inheriting the case's figures or flagging the row.
* **Image Reuse & Case Isolation:**
  * Total unique images: **1,346** (all `.jpg`; **670 images [49.78%]** carry subfigure labels like `figure_1a.jpg`, `figure_2b.jpg`).
  * Each unique image is referenced by **1 to 5 questions** (mean **3.44 ± 1.25**, median **4**): 145 images are used once, 148 twice, 325 three times, 427 four times, and 301 five times.
  * **Zero Cross-Case Image Leakage:** **0 images** are shared across different `case_id`s. Thus, splitting at the `case_id` level guarantees 100% visual and clinical separation between splits.

---

### 5. Question Competencies & Prompt-Template Architecture

#### 5.1 Competency Distribution
Every question in `metadata.jsonl` is tagged with **exactly 4 competencies** in `categories`:

| Competency | Question Count | Percentage of Dataset (%) | Published MedRAX Accuracy (%) |
| :--- | ---: | ---: | ---: |
| **Reasoning** | 2,500 | **100.00%** | — *(all questions)* |
| **Classification** | 1,517 | **60.68%** | 62.9% |
| **Comparison** | 1,026 | **41.04%** | 61.8% *(lowest)* |
| **Diagnosis** | 1,024 | **40.96%** | 62.5% |
| **Relationship** | 997 | **39.88%** | 63.1% |
| **Localization** | 983 | **39.32%** | 63.6% |
| **Characterization** | 981 | **39.24%** | 64.0% |
| **Detection** | 972 | **38.88%** | 64.1% *(highest)* |

#### 5.2 Structural Discovery: The 5 Fixed Competency Templates
Why does `reasoning` appear in 100% of rows, `classification` in ~60%, and the other 6 competencies in ~40% each? Combinatorial analysis of `categories` reveals that **all 2,500 questions come from only 5 distinct 4-competency combinations**, and **no clinical case ever repeats a combination** (`max_occurrences_per_case = 1`):

1. `classification,comparison,diagnosis,reasoning` — **522 questions (20.88%)**
2. `localization,comparison,relationship,reasoning` — **504 questions (20.16%)**
3. `classification,characterization,diagnosis,reasoning` — **502 questions (20.08%)**
4. `detection,classification,relationship,reasoning` — **493 questions (19.72%)**
5. `detection,localization,characterization,reasoning` — **479 questions (19.16%)**

* **Insight:** During benchmark creation, each of the 609 Eurorad cases was used to generate up to 5 questions—one for each of the 5 competency templates above—followed by filtering down to 2,500 questions.
* **Important Nuance on `'comparison'` vs. Multi-Image Questions:** In Part 12 of the notebook, it was hypothesized that `'Comparison'` has lower accuracy (61.8%) because multi-image comparison is harder. However, cross-tabulating `categories` with `num_images` shows that **47.66% of `'comparison'` questions (489 / 1,026) only reference a single image (`num_images = 1`)**, and the mean image count for `'comparison'` questions (**1.88**) is nearly identical to non-comparison questions (**1.83**). In ChestAgentBench, `'comparison'` frequently refers to **intra-image anatomical comparison** (e.g., comparing left vs. right hemithorax, or comparing mediastinal width to normal proportions) rather than strictly multi-image temporal comparison.

---

### 6. Textual & Clinical Metadata Analysis

#### 6.1 Question & Explanation Lengths
| Text Field | Mean ± SD (Words) | Min | 25% | Median | 75% | Max | Mean ± SD (Chars) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full `question` (Stem + Options)** | **122.27 ± 40.72** | 37 | 91 | 124 | 150 | 272 | 831.9 ± 266.8 |
| **Question Stem Only** | **33.84 ± 9.54** | 15 | 27 | 32 | 38 | 106 | — |
| **Explanation (`explanation`)** | **61.65 ± 12.21** | 33 | 53 | 60 | 69 | 127 | 414.1 ± 82.6 |

* **Lexical Patterns (Top N-grams):** Dominant unigrams (`chest`, `ray`, `figure`, `findings`, `ct`, `right`, `left`, `lung`, `mass`, `pleural`) and bigrams (`chest ray`, `based chest`, `ray figure`, `ray findings`, `likely diagnosis`, `pleural effusion`, `ct scan`) confirm that while Chest X-Ray (CXR) is the primary anchor, **chest CT findings (`ct scan`) are also heavily referenced** in multi-modal/multi-figure Eurorad cases.

#### 6.2 Recovering Patient Demographics from Question Stems
Although `metadata.jsonl` lacks explicit `age` or `sex` columns, regular-expression extraction across the clinical stems recovers demographic metadata for roughly half of the cases, closely matching the MedRAX paper's reported cohort statistics (Mean Age: 46, Male: 55.4%):
* **Patient Age Extracted:** Found in **497 questions (19.88%)** spanning **315 unique cases (51.72% of cases)** → Case-level **Mean Age: 44.09 ± 21.75 years**, **Median: 45.0 years**, **Range: 3 to 95 years** (IQR: 25–60 years).
* **Patient Sex Extracted:** Found in **473 questions (18.92%)** spanning **304 unique cases (49.92% of cases)** → **168 Male (55.26%)** vs. **136 Female (44.74%)**.

---

### 7. Published Baseline Performance (ICML 2025 Benchmark Context)

| Model | Paradigm / Size | Overall Accuracy (%) | Gap to MedRAX |
| :--- | :--- | :---: | :---: |
| **Random Guessing (6 choices)** | Uniform Baseline | 16.7% | -46.4% |
| **LLaVA-Med** | Medical VLM (Open-source) | 28.7% | -34.4% |
| **CheXagent** | Chest X-Ray Specialist VLM | 39.5% | -23.6% |
| **Longest-Option Heuristic (Ours)** | *Surface-Artifact Baseline (No Image/Text)* | *44.4%* | *-18.7%* |
| **GPT-4o** | Proprietary Frontier VLM | 56.4% | -6.7% |
| **Llama-3.2-90B Vision** | Open-Weights Frontier VLM | 57.9% | -5.2% |
| **MedRAX** | Agentic Tool-Use Framework (GPT-4o backbone) | **63.1%** | **—** |

---
---

## Part II: What Information Should Be Included in a Rigorous EDA Dataset Report

When conducting Exploratory Data Analysis (EDA) for a **Multimodal / Medical VQA Thesis**, a complete EDA must go beyond basic row counts and histograms. Below is the standard 10-pillar framework of information that should be documented in an EDA dataset report, along with the current status for **ChestAgentBench**.

### 1. Dataset Provenance, Scope, & Governance
* **What should be included:**
  * Origin of the raw clinical data (e.g., institution/registry, geographic region, collection period, peer-review status).
  * Benchmark generation pipeline (human-authored vs. LLM-synthesized from clinical reports, prompt templates used, verification/filtering protocol).
  * Licensing, patient privacy/de-identification compliance, and intended use (e.g., evaluation-only benchmark vs. training set).
  * Exact file inventory, storage footprint, and checksums/versions.
* **Status in your EDA:** Covered (`wanglab/chest-agent-bench`, Eurorad source, `metadata.jsonl` + `figures.zip`, 5 prompt templates identified).

### 2. Schema, Data Types, & Referential Integrity
* **What should be included:**
  * Complete Data Dictionary (column name, expected type, actual parsed type, semantic grain, example values).
  * Missing value audit: explicit `null`/`NaN` counts **and** implicit missing values (empty strings `""`, empty lists `[]`, placeholder strings like `"N/A"`).
  * Primary key and foreign key uniqueness verification (`question_id`, `case_id`, `images` ↔ `image_source_urls` 1-to-1 correspondence).
  * Serialization/parsing pitfalls (such as the `int64`/`float64` underscore precision loss on `question_id` and `full_question_id`).
* **Status in your EDA:** Covered and audited (including the `question_id` precision-loss fix and the 1 empty-image list `[]` in `case_id = 548`).

### 3. Hierarchical Cardinality & Split Hygiene
* **What should be included:**
  * Multi-level entity hierarchy: **Patient / Clinical Case (`case_id`) $\rightarrow$ Imaging Study / Figure (`images`) $\rightarrow$ Question (`question_id`)**.
  * Cardinality distributions at each level (questions per case, images per case, images per question, questions per image).
  * Cross-case leakage verification: confirming whether any image or clinical text is shared across multiple `case_id`s.
  * **Split strategy specification:** If you create train/validation/test or few-shot splits, splits **must be grouped by `case_id`** (`GroupKFold` / `GroupShuffleSplit`) so images and clinical histories from the same patient never appear in both prompt/training and test sets.
* **Status in your EDA:** Covered (609 cases, 0 cross-case shared images, hierarchical distributions quantified).

### 4. Target / Label Distribution & Shortcut Bias Audit
* **What should be included:**
  * Label class balance (`A`–`F` frequency vs. uniform expectation).
  * Structural format consistency (e.g., verifying whether all questions truly have 6 options or if some have 5 options).
  * **Surface-level shortcut biases:**
    * *Positional bias:* Over-representation of specific option letters (`B` and `C` = 72.96%).
    * *Length/verbosity bias:* Comparing word/character counts of correct options vs. distractors (longest option = 44.36% accuracy).
    * *Lexical/hedging cues:* Whether qualifiers like *"most likely"*, *"characteristic of"*, *"consistent with"*, or *"excludes"* appear disproportionately in the correct option compared to distractors.
* **Status in your EDA:** Positional and length biases are now fully quantified; lexical cue analysis across correct vs. distractor options is a great next extension.

### 5. Textual Modality Analysis (Questions, Options, & Explanations)
* **What should be included:**
  * Token, word, and character length distributions separated into **question stem**, **individual answer options (`A`–`F`)**, and **explanation (`explanation`)** (essential for VLM context-window budgeting).
  * Question framing & opening patterns (`Based on...`, `In the chest X-ray...`, clinical vignette openings).
  * Unigram/bigram/trigram frequency and clinical entity coverage (anatomical regions, imaging modalities mentioned like CXR vs. CT vs. MRI, pathology terms).
  * **Distractor quality analysis:** Semantic similarity (e.g., via BioClinicalBERT / PubMedBERT embeddings) between the correct option and the 5 distractors to measure question difficulty.
* **Status in your EDA:** Word/char distributions (overall, stem, options, explanations) and n-grams are complete; embedding-based distractor similarity is optional for deeper thesis analysis.

### 6. Visual Modality Analysis (Metadata + Pixel-Level Image EDA)
* **What should be included:**
  * **Metadata level:** Number of images per question, subfigure prevalence (`figure_1a`/`1b`), file formats, and verification that every path in `metadata.jsonl` exists inside `figures.zip`.
  * **Pixel / File level (requires extracting `figures.zip`):**
    * Image resolution distribution (width, height, aspect ratio, megapixels) and impact of VLM resizing/patching (e.g., $224\times224$ vs. $336\times336$ vs. dynamic high-res tiling).
    * Color mode & channel check (`L` 8-bit grayscale vs. `RGB` 24-bit pseudo-color vs. `RGBA`), and whether `RGB` images contain color overlays (e.g., PET-CT, Doppler, or colored arrows).
    * Pixel intensity statistics (mean, std, contrast/entropy, blank/corrupted image check).
    * **Visual Leakage / Burnt-in Annotation Audit:** Medical case report figures (like Eurorad) frequently contain **burnt-in arrows, asterisks, calipers, or text labels (`A`, `B`, `L`, `R`)** drawn directly on the image by radiologists. Identifying what fraction of images contain burnt-in visual markers is a high-value insight for a Medical VQA thesis.
* **Status in your EDA:** Metadata-level image EDA is complete; **pixel-level image EDA on `figures.zip` is not yet run** (skipped in the notebook to save Colab disk space) and should be added when inspecting the actual images.

### 7. Multimodal & Cross-Variable Interactions (Bivariate / Multivariate EDA)
* **What should be included:**
  * **Competency $\times$ Number of Images:** Do `'comparison'` or `'relationship'` questions actually use more images than `'detection'` or `'localization'` questions?
  * **Competency $\times$ Question Length:** Are diagnostic/reasoning questions significantly longer in stem or option length?
  * **Answer Choice $\times$ Competency / Image Count:** Does the `B`/`C` positional bias hold uniformly across all 5 competency templates?
  * **Modality Co-occurrence:** How often does a single case mix a Chest X-Ray (`figure_1.jpg`) with a Chest CT (`figure_2.jpg`), requiring cross-modality synthesis rather than CXR-only reading?
* **Status in your EDA:** Competency $\times$ Image Count interaction is analyzed above; cross-modality (CXR + CT) case quantification is a high-impact addition.

### 8. Clinical & Demographic Representation
* **What should be included:**
  * Patient age distribution (pediatric vs. adult vs. geriatric representation) and sex balance.
  * Anatomical & pathology taxonomy distribution (e.g., infectious, neoplastic, vascular, traumatic, congenital, pleural, mediastinal).
  * Imaging projection/view distribution (PA, AP, Lateral, Decubitus, CT axial/coronal).
* **Status in your EDA:** Age (mean 44.1 yrs across 315 cases) and Sex (55.3% Male across 304 cases) have been extracted via regex from the question stems; categorizing cases by pathology group is recommended for subgroup error analysis.

### 9. Data Quality, Anomalies, & Threats to Validity
* **What should be included:**
  * Explicit table of anomalies with row IDs, severity, and remediation rule:
    1. **Zero-image question (`548_8353802131072`):** Missing image list `[]` (1 row, 0.04%).
    2. **5-option questions:** 40 rows (1.60%) missing option `F`.
    3. **Positional bias (`B`/`C` = 72.96%)** & **Option-length bias (longest = 44.36%)**.
    4. **ID parsing hazard:** Underscore numeric strings in `question_id` / `full_question_id`.
    5. **Pre-training contamination risk:** Because Eurorad cases are publicly accessible on the web (`image_source_urls`), frontier VLMs may have seen the underlying case reports during pre-training.
* **Status in your EDA:** All 5 quality/validity issues are now documented and quantified.

### 10. Evaluation Protocol & Error Analysis Readiness
* **What should be included:**
  * Non-trivial sanity baselines: Random Uniform (16.67%), Majority Class `B` (43.24% unshuffled), Longest-Option Heuristic (44.36%), and **Question-Only (Blind LLM) Baseline** (testing how many questions an LLM can answer from clinical history + option elimination *without* seeing the chest X-ray).
  * Debiased evaluation protocol: Circular shifting or random permutation of options across runs (`CircularEval` / option shuffling).
  * Stratified reporting templates: Accuracy broken down by (a) Competency (8 tags / 5 templates), (b) Single-image vs. Multi-image (`num_images == 1` vs. $\ge 2$), (c) Modality (CXR-only vs. CXR+CT), and (d) Option length rank.

---

## Summary of Files in `Chest-Agent-Bench-EDA/outputs`

* **Figures (`outputs/figures/`):**
  * `basic_distributions.png` — Images per question & questions per clinical case
  * `question_lengths.png` — Question word count histogram & boxplot
  * `question_ngrams.png` — Top 10 unigrams and bigrams in questions
  * `answer_distribution.png` — Ground-truth option distribution (`A`–`F`) vs. uniform baseline
  * `competency_distribution.png` — Clinical competency counts across the 2,500 questions
  * `image_reuse_distribution.png` — Frequency of image reuse across questions
  * `published_overall_accuracy.png` — Published 2025 baseline accuracies on ChestAgentBench
* **Tables (`outputs/tables/`):**
  * `data_dictionary.csv` — 11-column schema definition and missingness
  * `basic_statistics.csv` — Core dataset counts and averages
  * `answer_distribution.csv` — Option counts and percentages (`A`–`F`)
  * `category_distribution.csv` — Competency counts and percentages
  * `image_statistics.csv` — Per-image question usage counts (1,346 unique images)
  * `quality_issues.csv` — Summary of dataset quality issues and recommended actions
  * `published_benchmarks.csv` — Baseline model accuracy table
  * `research_opportunities.csv` — Thesis research directions derived from EDA
