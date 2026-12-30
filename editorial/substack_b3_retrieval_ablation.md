# Where Does RAG Gain Actually Come From? I Ablated 6 Retrieval Methods Across 200 Multi-Hop and Biomedical Queries

*Teams bolt on RRF hybrid search, cross-encoder rerankers, HyDE, and graph expansion assuming every layer adds accuracy. Across 200 dual-domain queries on a shared 2,000-document corpus, plain 13ms dense search beat every heavier stack on Recall@5 — and 100% biomedical recall still left Qwen3-4B stuck at 35%.*

---

## The short version

- **6-method controlled ablation (`n = 200` queries = `100` multi-hop Wikipedia + `100` biomedical PubMedQA; `2,000` shared documents; identical `Qwen/Qwen3-4B` FP16 generator):**
- **Plain Dense (`BAAI/bge-base-en-v1.5`) topped retrieval at 12.9 ms:** **94.2% Recall@5**, **97.0% MRR@10**, **94.5% nDCG@10** pooled (`88.5%` R@5 on multi-hop Wiki; `100.0%` R@5 & `100.0%` MRR on PubMedQA).
- **HyDE burned 335× more retrieval time (`4,319 ms` vs. `12.9 ms`) for essentially the same answer quality:** Pooled F1 moved from `45.8%` to `46.3%` (`+0.5 pp`), while pooled Recall@5 actually dipped (`94.2% → 93.0%`).
- **Equal-weight Hybrid RRF (`BM25 + Dense`) *hurt* multi-hop Wiki retrieval (`88.5% → 80.5%` R@5, `57.6% → 51.7%` F1):** Because BM25 (`66.5%` R@5) trailed Dense by 22 points on multi-hop entity questions, unweighted rank fusion dragged lexical false positives into the top-5 context window.
- **Cross-Encoder Reranking (`285 ms`) & 2-Hop Entity-Graph PPR (`991 ms`) recovered part of the RRF drop (`80.5% → 83.5%` R@5 on Wiki),** yet still trailed plain 13ms Dense (`88.5%` R@5, `57.6%` F1).
- **The diagnostic lesson on Biomedical QA (`PubMedQA`, `n = 100`):** Every single method achieved **`99%–100%` Recall@5** — yet end-to-end answer accuracy flatlined at **`32%–35%`**. Before you spend weeks optimizing retrieval latency and graph hops, check whether your retriever is already at 99% and your *generator* is the bottleneck.

---

## Side-by-side results across both domains

### Multi-Hop Wikipedia (`HotpotQA`, `n = 100`)

| Method | Recall@5 (95% CI) | MRR@10 | nDCG@10 | Answer F1 | Exact Match | Retrieval Latency |
|---|---:|---:|---:|---:|---:|---:|
| **BM25 (Sparse)** | 66.5% [60.5, 72.5] | 79.0% | 70.4% | 44.1% | 33.0% | **12.8 ms** |
| **Dense (`BGE-base`)** | **88.5%** [83.5, 93.0] | **94.0%** | **88.9%** | **57.6%** | **45.0%** | 13.2 ms |
| **Hybrid RRF** | 80.5% [75.0, 85.5] | 86.8% | 81.0% | 51.7% | 36.0% | 26.5 ms |
| **Hybrid + Cross-Encoder** | 83.5% [78.5, 88.0] | 92.0% | 85.6% | 48.5% | 35.0% | 235.4 ms |
| **HyDE (`Qwen3-4B` → BGE)** | 86.0% [81.0, 90.5] | 92.3% | 85.5% | 57.5% | **45.0%** | 3,132.3 ms |
| **Entity-Graph 2-Hop PPR** | 83.5% [78.5, 88.0] | 92.0% | 85.8% | 49.5% | 36.0% | 892.7 ms |

### Biomedical QA (`PubMedQA`, `n = 100`)

| Method | Recall@5 (95% CI) | MRR@10 | nDCG@10 | Answer F1 | Exact Match | Retrieval Latency |
|---|---:|---:|---:|---:|---:|---:|
| **BM25 (Sparse)** | 99.0% [97.0, 100.0] | 98.0% | 98.3% | **35.0%** | **35.0%** | **10.1 ms** |
| **Dense (`BGE-base`)** | **100.0%** [100.0, 100.0] | **100.0%** | **100.0%** | 34.0% | 34.0% | 12.6 ms |
| **Hybrid RRF** | **100.0%** [100.0, 100.0] | 99.3% | 99.5% | 32.0% | 32.0% | 24.0 ms |
| **Hybrid + Cross-Encoder** | 99.0% [97.0, 100.0] | 98.5% | 98.6% | 34.0% | 34.0% | 334.5 ms |
| **HyDE (`Qwen3-4B` → BGE)** | **100.0%** [100.0, 100.0] | 98.3% | 98.8% | **35.0%** | **35.0%** | 5,504.8 ms |
| **Entity-Graph 2-Hop PPR** | 99.0% [97.0, 100.0] | 98.5% | 98.6% | 34.0% | 34.0% | 1,089.8 ms |

![Dual-domain retrieval ablation across 200 queries](figures/b3_dual_domain_ablation.png)

![Retrieval latency tax vs pooled Answer F1](figures/b3_latency_vs_f1.png)

---

## Three production rules backed by this ablation

1. **Always separate Recall@k from Answer F1 in your RAG dashboard.** On PubMedQA, a team looking only at end-to-end F1 (`34%`) might waste a month building HyDE (`5.5 seconds` per query!) or a knowledge graph (`1.1 seconds`), never realizing their retriever already hit **100.0% Recall@5** in `12.6 ms`. Upgrade the generator or enable reasoning instead.
2. **Do not blindly enable equal-weight RRF without checking BM25 standalone.** If BM25 trails your dense encoder by 20+ points on your domain, naive `1/(60+rank)` fusion actively degrades top-k precision. Weight the fusion or use a cross-encoder over a larger dense+sparse candidate pool (`top-30 → top-5`).
3. **Treat HyDE as a niche cold-query rescue tool, never an always-on default.** Paying **335×** retrieval latency (`4.3s` vs. `13ms`) for zero Recall@5 gain is a terrible latency trade-off unless your queries are ultra-short and completely vocab-mismatched from your corpus.

---

## Reproduce

Frozen 200-query benchmark, 2,000-document corpus, Colab GPU script, and all 15 pairwise bootstrap intervals: [github.com/nankris/rag-retrieval-ablation-matrix](https://github.com/nankris/rag-retrieval-ablation-matrix).
