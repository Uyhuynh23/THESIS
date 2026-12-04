# Research: Memory Compaction Techniques for Workflow Memory

> **Status**: Research & Design Phase (not yet implemented in Phase 1).
> **Context**: In online ChestAgentBench evaluation (~2,500+ questions across ~600 cases), storing one new workflow per succeeded task causes the FAISS workflow bank to grow linearly ($O(N)$). Over hundreds of tasks, this introduces **near-duplicate workflows**, **retrieval noise**, and **higher prompt token overhead**.

---

## 1. Why Workflow Memory Needs Compaction

As the memory grows from $W_1 \dots W_{50}$ to $W_1 \dots W_{1000+}$:
1. **Redundancy**: Many ChestAgentBench questions share identical clinical patterns (e.g., *"Compare left vs. right lung opacity"* or *"Verify pneumothorax with segmentation + visual inspection"*). Top-$K$ KNN may return 3 near-identical workflows instead of 3 diverse, complementary ones.
2. **Retrieval Latency & Dilution**: While FAISS `IndexFlatIP` is fast even at $10^4$ vectors, redundant clusters crowd out rare/specialized diagnostic workflows in the top-$K$ window.
3. **Compositional Depth Bloat**: If new workflows continuously reference sub-workflows, unpruned chains can become verbose when expanded into the prompt.

---

## 2. Five Memory Compaction Strategies (Ranked for ChestAgentBench)

### Strategy A: Semantic Deduplication & Merging (Cosine Thresholding)
- **Mechanism**: Before or periodically after adding $W_{\text{new}}$, compute its cosine similarity against existing workflows in FAISS. If $\text{sim}(W_{\text{new}}, W_{\text{old}}) \ge \tau_{\text{merge}}$ (e.g., $\tau = 0.88$):
  - **Option A1 (Skip / Reinforce)**: Do not add $W_{\text{new}}$ as a separate vector; instead increment `support_count` on $W_{\text{old}}$ and merge any novel `pitfalls_avoided` / `key_insights`.
  - **Option A2 (LLM Merge)**: Ask Gemini 3.5 Flash Lite to synthesize $W_{\text{old}}$ and $W_{\text{new}}$ into a single, cleaner canonical workflow $W_{\text{merged}}$ and replace $W_{\text{old}}$ in FAISS.
- **Pros**: Directly eliminates duplicate clusters; keeps top-$K$ diverse.
- **Cons**: Requires careful threshold tuning ($\tau$ too low over-generalizes distinct pathologies).

### Strategy B: Utility-Based Pruning (Success-Rate & Recency Eviction)
- **Mechanism**: Our `Workflow` schema already tracks `retrieval_count` and `helpful_count`! Define a utility score:
  $$\text{Utility}(W_i) = \frac{\text{helpful\_count}_i + \alpha}{\text{retrieval\_count}_i + \alpha + \beta} \cdot \exp(-\lambda \cdot \text{age}_i)$$
  When memory exceeds a capacity budget $M_{\max}$ (e.g., 150 workflows), evict workflows with low empirical helpfulness (retrieved often, rarely leads to a correct answer) or zero retrievals over a long window.
- **Safety Guard**: Never evict a workflow that is referenced as a `sub_workflows` dependency of a high-utility compositional workflow without either re-linking or inlining its steps first.
- **Pros**: Self-correcting — removes noisy or misleading workflows induced from lucky guesses.

### Strategy C: Hierarchical Abstraction / Compositional Consolidation (AWM-Style)
- **Mechanism**: Inspired by *Agent Workflow Memory (AWM)* (Wang et al.) and *Agentic Plan Caching*:
  - Periodically (e.g., every 50–100 tasks), cluster workflows by `task_categories` + FAISS k-means/agglomerative clustering.
  - For each cluster of 5–10 concrete workflows, prompt the LLM to induce **1–2 abstract Meta-Workflows** (e.g., `"Meta-Workflow: Multi-View Localization & Laterality Verification"`).
  - Archive the leaf workflows (or keep only the top exemplar per cluster) and index the Meta-Workflows in FAISS.
- **Pros**: Directly leverages **compositional workflows** to compress $10\times$ into reusable clinical playbooks.

### Strategy D: Diversity-Aware Retrieval (MMR — Maximal Marginal Relevance)
- **Mechanism**: Instead of pure top-$K$ KNN, retrieve top-$3K$ candidates from FAISS and re-rank using MMR:
  $$\text{MMR}(W_i) = \lambda \cdot \text{sim}(q, W_i) - (1 - \lambda) \cdot \max_{W_j \in S} \text{sim}(W_i, W_j)$$
  where $S$ is the already-selected set.
- **Pros**: Zero information loss (no deletion needed) while guaranteeing the $K$ injected workflows cover distinct reasoning angles. Very easy to add to `FAISSWorkflowMemory.retrieve_knn()`.

### Strategy E: Sub-Workflow Inlining & Graph Compaction
- **Mechanism**: For compositional workflows (`sub_workflows: ["W1", "W4"]`), if a leaf workflow `W1` is only used inside `W7` and rarely retrieved standalone, inline `W1`'s steps into `W7` and remove `W1` from the FAISS index.
- **Pros**: Keeps compositional chains shallow (depth $\le 1$) and prevents dangling references after pruning.

---

## 3. Recommended Roadmap for Phase 2 (Implementation)

1. **First (Low-Risk, Immediate Gain)**: Add **MMR diversity re-ranking** (Strategy D) in `retrieve_knn()` + **Cosine Deduplication** at $\tau = 0.90$ (Strategy A1) in `add_workflow()`.
2. **Second (Periodic Consolidation)**: Every $N=100$ tasks, run an offline **Cluster-and-Abstract** job (Strategy C) + **Utility Pruning** (Strategy B) using `helpful_count / retrieval_count` already logged in `workflows.json`.
3. **Evaluation Metric**: Compare:
   - Uncompacted FAISS Memory vs. Compacted Memory (at $M_{\max} = 50, 100, 200$)
   - Track **Accuracy (%)**, **Average Prompt Tokens per Task**, and **Memory Size**.
