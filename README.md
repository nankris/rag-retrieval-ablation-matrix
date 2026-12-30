# RAG Retrieval Ablation Matrix: 6 Retrieval Methods Across 200 Dual-Domain Queries (Multi-Hop Wikipedia & Biomedical PubMedQA)

A controlled ablation isolating where retrieval and end-to-end RAG gains actually come from across **six retrieval methods** (`BM25`, `Dense BGE`, `Hybrid RRF`, `Hybrid + Cross-Encoder Reranker`, `HyDE`, and `2-Hop Entity-Graph PPR`), evaluated on **200 frozen queries** (`100` multi-hop HotpotQA + `100` biomedical PubMedQA) sharing a **2,000-document corpus** and an identical **`Qwen/Qwen3-4B` (FP16)** generator.

---

## Executive Summary

1. **Plain Dense Bi-Encoder (`BAAI/bge-base-en-v1.5`) won retrieval across both domains at 12.9 ms:** **94.2% Recall@5**, **97.0% MRR@10**, **94.5% nDCG@10** pooled (`88.5%` R@5 on multi-hop Wiki; `100.0%` R@5 / `100.0%` MRR on biomedical PubMedQA).
2. **HyDE is 335× slower than Dense (`4,319 ms` vs. `12.9 ms`) for virtually identical end-to-end QA (`46.3%` vs. `45.8%` F1):** Generating a hypothetical answer with `Qwen3-4B` before embedding slightly *hurt* pooled Recall@5 (`94.2% → 93.0%`) while exploding retrieval latency from `13 ms` to `4.3 seconds`.
3. **Naive Hybrid RRF (`BM25 + Dense`) diluted Dense on multi-hop Wiki (`88.5% → 80.5%` R@5, `57.6% → 51.7%` F1):** When sparse BM25 lags dense embeddings by 22 points (`66.5%` vs. `88.5%`), equal-weight Reciprocal Rank Fusion pulls lexical distractors into the top-5 window.
4. **The Biomedical Retrieval-vs-Reasoning Bottleneck (`100%` Recall@5 → `34%` Answer F1):** On PubMedQA (`n = 100`), **every single retrieval method achieved `99%–100%` Recall@5**, yet end-to-end `Qwen3-4B` answer accuracy flatlined at **`32%–35%`**. Once retrieval hits ceiling, adding cross-encoder rerankers (`335 ms`), graph expansion (`1,090 ms`), or HyDE (`5,505 ms`) buys **zero** end-to-end accuracy — all remaining error lives inside the generator.

---

## Full Results Across Both Domains (`n = 200` Queries, `2,000` Shared Docs)

### Multi-Hop Wikipedia (`HotpotQA`, `n = 100`)

| Method | Recall@5 (95% CI) | MRR@10 | nDCG@10 | Answer F1 | Answer EM | Retrieval Latency | Total Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1: BM25 (Sparse)** | 66.5% [60.5, 72.5] | 79.0% | 70.4% | 44.1% | 33.0% | **12.8 ms** | **649 ms** |
| **M2: Dense (`BGE-base`)** | **88.5%** [83.5, 93.0] | **94.0%** | **88.9%** | **57.6%** | **45.0%** | 13.2 ms | 660 ms |
| **M3: Hybrid RRF** | 80.5% [75.0, 85.5] | 86.8% | 81.0% | 51.7% | 36.0% | 26.5 ms | 693 ms |
| **M4: Hybrid + Cross-Encoder** | 83.5% [78.5, 88.0] | 92.0% | 85.6% | 48.5% | 35.0% | 235.4 ms | 841 ms |
| **M5: HyDE (`Qwen3-4B` → BGE)** | 86.0% [81.0, 90.5] | 92.3% | 85.5% | 57.5% | **45.0%** | 3,132.3 ms | 3,762 ms |
| **M6: Entity-Graph 2-Hop PPR** | 83.5% [78.5, 88.0] | 92.0% | 85.8% | 49.5% | 36.0% | 892.7 ms | 1,498 ms |

### Biomedical QA (`PubMedQA`, `n = 100`)

| Method | Recall@5 (95% CI) | MRR@10 | nDCG@10 | Answer F1 | Answer EM | Retrieval Latency | Total Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1: BM25 (Sparse)** | 99.0% [97.0, 100.0] | 98.0% | 98.3% | **35.0%** | **35.0%** | **10.1 ms** | **908 ms** |
| **M2: Dense (`BGE-base`)** | **100.0%** [100.0, 100.0] | **100.0%** | **100.0%** | 34.0% | 34.0% | 12.6 ms | 970 ms |
| **M3: Hybrid RRF** | **100.0%** [100.0, 100.0] | 99.3% | 99.5% | 32.0% | 32.0% | 24.0 ms | 977 ms |
| **M4: Hybrid + Cross-Encoder** | 99.0% [97.0, 100.0] | 98.5% | 98.6% | 34.0% | 34.0% | 334.5 ms | 1,321 ms |
| **M5: HyDE (`Qwen3-4B` → BGE)** | **100.0%** [100.0, 100.0] | 98.3% | 98.8% | **35.0%** | **35.0%** | 5,504.8 ms | 6,457 ms |
| **M6: Entity-Graph 2-Hop PPR** | 99.0% [97.0, 100.0] | 98.5% | 98.6% | 34.0% | 34.0% | 1,089.8 ms | 2,073 ms |

### Pooled Summary (`n = 200`)

| Method | Recall@5 (95% CI) | MRR@10 | nDCG@10 | Answer F1 | Answer EM | Retrieval Latency |
|---|---:|---:|---:|---:|---:|---:|
| **M1: BM25** | 82.8% [79.5, 85.8] | 88.5% | 84.3% | 39.5% | 34.0% | **11.5 ms** |
| **M2: Dense (`BGE-base`)** | **94.2%** [92.0, 96.5] | **97.0%** | **94.5%** | 45.8% | 39.5% | 12.9 ms |
| **M3: Hybrid RRF** | 90.2% [87.5, 92.8] | 93.1% | 90.2% | 41.8% | 34.0% | 25.2 ms |
| **M4: Hybrid + Reranker** | 91.2% [88.5, 93.8] | 95.2% | 92.1% | 41.2% | 34.5% | 284.9 ms |
| **M5: HyDE** | 93.0% [90.5, 95.3] | 95.3% | 92.2% | **46.3%** | **40.0%** | 4,318.6 ms |
| **M6: Entity-Graph 2-Hop** | 91.2% [88.5, 93.8] | 95.2% | 92.2% | 41.8% | 35.0% | 991.2 ms |

![Dual-domain retrieval Recall@5 and end-to-end Answer F1 across all 6 methods](figures/b3_dual_domain_ablation.png)

![Retrieval latency tax vs pooled Answer F1 on log scale](figures/b3_latency_vs_f1.png)

---

## Repository Structure

```text
├── b3_queries_200.jsonl              # Frozen 200 queries (100 HotpotQA + 100 PubMedQA) with audited gold IDs
├── b3_corpus.jsonl                   # Shared 2,000-document corpus (1,000 Wiki + 1,000 Bio)
├── b3_retrieval_ablation_colab.py    # Self-contained Colab GPU runner (all 6 methods + Qwen3-4B QA + 10K bootstraps)
├── requirements.txt                  # Python dependencies
├── results/
│   ├── summary.json                  # Full per-domain & pooled stats + all 15 pairwise bootstrap CIs
│   └── manifest.json                 # Run metadata & SHA-256 checksums
├── figures/
│   ├── b3_dual_domain_ablation.png   # Side-by-side Wiki vs. Bio Recall@5 and Answer F1
│   └── b3_latency_vs_f1.png          # Log-scale latency vs. Answer F1 tradeoff
└── editorial/
    └── substack_b3_retrieval_ablation.md
```

---

## How to Reproduce

### Offline Self-Test (CPU)
```bash
python -m py_compile b3_retrieval_ablation_colab.py
python b3_retrieval_ablation_colab.py --self-test
```

### Full Colab GPU Run (T4 / L4 / A100)
```bash
pip install -q -r requirements.txt
python b3_retrieval_ablation_colab.py --pilot   # 10-query smoke test (~3 min)
python b3_retrieval_ablation_colab.py           # Full 200-query matrix (~40 min on T4)
```

---

## Limitations

- The 2,000-document shared corpus is medium-sized; sparse BM25 + cross-encoder reranking tends to gain relatively more leverage at 100K–10M+ document scales or on exact identifier/SKU queries where dense embeddings blur rare tokens.
- PubMedQA answers (`yes`/`no`/`maybe`) are evaluated strictly by exact match / F1 under `Qwen/Qwen3-4B` (non-thinking FP16); enabling thinking mode or using a stronger biomedical generator would raise the `34%–35%` generator ceiling without changing the `99%–100%` retrieval saturation finding.
