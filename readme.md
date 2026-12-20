# When Do Graph Neural Networks Beat Boosted Trees?

### An Empirical Cross-Scale Asymmetric-Cost and Disruption Stress-Test Study

[Dataset DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.5281%2Fzenodo.13652826)  [Hardware](https://www.google.com/search?q=https%3A%2F%2Fcolab.research.google.com%2F)

Official reproducibility repository for the manuscript:

> **Ikfan Putra Maesru Dwi Pradana** (Data Science Study Program, Telkom University, Surabaya, Indonesia).\
> *When Do Graph Neural Networks Beat Boosted Trees? An Empirical Cross-Scale Asymmetric-Cost and Disruption Stress-Test Study.*

---

## 1. Repository & Certified Artifacts

* **Execution Notebook (GitHub):** `SupplyGraph_METRLA_Empirical_StressTest_Refactored_(2).ipynb` (end-to-end Phases 0 to 12 with automated quality-control certification guards).
* **Full Certified Results, Raw CSVs, Bootstrap NPZs, & 300-DPI Figures (Google Drive):**\
  [Access Full Certified Artifacts on Google Drive](https://drive.google.com/drive/folders/1vnBpACxhm73pWZVqmTR27YBUfewuwDHa?usp=sharing)

The Google Drive archive contains all 13 certified `QUICK_RUN = False` artifacts generated on an NVIDIA L4 GPU, including:

* `run_config_and_env.json`, `data_hashes.json`, and `sg_tuned_params.json`
* `phase2_eda_signals.csv` and `phase2_graph_topology.csv`
* `phase4_audit_report_A1_A11.csv` (leakage and invariance certification)
* `phase6_supplygraph_raw.csv`, `phase6_metrla_raw.csv`, and per-window cost `.npz` files
* `phase7_clean_supplygraph_summary.csv` and `phase7_clean_metrla_summary.csv`
* `phase8_stress_supplygraph_summary.csv` and `phase8_stress_metr-la_summary.csv` (plus raw files)
* `phase9_paired_block_bootstrap_stats.csv` ($B=1{,}000$ circular block bootstrap)
* `phase10_wego_ablation_raw.csv`, `phase10_edge_type_ablation_raw.csv`, `phase10_alpha_beta_sensitivity_raw.csv`, and `phase10_window_sensitivity_raw.csv`
* Publication-ready 300-DPI figures (`fig1_supplygraph_eda.png` through `fig4_supplygraph_p1_p2_and_sensitivity.png`)

---

## 2. Benchmarks & Verified Data Integrity

All experiments use public, non-proprietary benchmarks verified by SHA-256 content hashes before training:

| Benchmark | Nodes ($N$) | Steps ($T$) | Features ($F$) | Zero / Missingness Regime | Verified Source / SHA-256 Prefix |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **SupplyGraph** | 41 | 221 (daily) | 6 | 46.14% **true zero** sales | Zenodo [10.5281/zenodo.13652826](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.5281%2Fzenodo.13652826) / `c568bdaf801ade33` |
| **METR-LA** | 207 | 34,272 (5-min) | 3 | 8.11% **masked missing** sensors (`0.0` mph) | Li et al. (ICLR 2018) / `4f62c66508af3b54` |

---

## 3. Experimental Protocol Summary

* **Unified Asymmetric Objective:** Masked pinball loss aligned with shortage penalty $\alpha = 3.0$ and holding penalty $\beta = 1.0$ (critical fractile $\tau = 0.75$).
* **Feature Parity Across Model Families:**
  * **Quantile GBDTs (`LightGBM`, `XGBoost`, `CatBoost`):** Four progressively enriched variants: `(a) local_zero`, `(b) local_nan`, `(c) nbr_nan` (explicit 1-hop graph neighborhood lags), and `(d) nbr_nan_traindrop` (Protocol P2 random-node dropout training, $p_{\text{drop}} = 0.20$).
  * **Graph Neural Networks:** Static baselines (`Static_GCN`, `Static_GAT`, `Static_GraphSAGE`), hybrid recurrent ST-GNNs with explicit ego self-projection $W_{\text{ego}}$ (`Hybrid_GCN_GRU`, `Hybrid_GAT_GRU`, `Hybrid_SAGE_GRU`), and a re-implemented `STGCN_Style_Reimpl` baseline on METR-LA (evaluated under both P1 clean training and P2 matched random-node dropout).
* **Statistical Validation:** Paired circular temporal block bootstrap ($B = 1{,}000$, block size 7 on SupplyGraph, block size 24 on METR-LA) with nonparametric Cliff's $\delta$ effect sizes.
* **Disruption Stress-Testing (10% to 30%):** Raw-space corruption prior to scaling across `random_edge`, `random_node`, `targeted_hub_feat_only`, and `targeted_hub_feat_and_edge`.

---

## 4. Key Certified Findings (`QUICK_RUN = False`, NVIDIA L4)

| Evaluation Regime | Winning Model | Key Certified Metric | Contrast vs. Best ST-GNN |
| :--- | :--- | :--- | :--- |
| **SupplyGraph Clean ($h=1$)** | `LightGBM_a/b` | Cost **569.89** (MAE 362.36) | `Hybrid_GAT_GRU`: 719.00 (+26.2%) |
| **SupplyGraph Clean ($h=3, 7$)** | `LightGBM_c_nbr_nan` | Cost **577.55** ($h=3$), **621.04** ($h=7$) | Beats all ST-GNNs across all horizons |
| **METR-LA Clean ($h=3, 6, 12$)** | `LightGBM_c_nbr_nan` | Cost **4.452**, **5.188**, **6.056** | Best ST-GNN: 4.761, 5.476, 6.376 |
| **Paired Block Bootstrap ($B=1{,}000$)** | `LightGBM_c_nbr_nan` | **8/8** 95% CIs exclude zero | Statistically significant on both benchmarks |
| **SupplyGraph 30% Hub Outage (P1)** | `LightGBM_c_nbr_nan` | **1396.57** (+143.7% rel.) | ST-GNNs: 1468.40–1477.00 (+96.5%–103.1% rel.) — *Relative-vs-Absolute Paradox* |
| **SupplyGraph 30% Hub Outage (P2)** | `LightGBM_d_nbr_nan_traindrop` | **891.51** (+49.7% rel.) | P2 ST-GNNs: 1478.45–1486.74 (+65.8%–66.8% costlier) |
| **METR-LA 30% Hub Outage (P2)** | `LightGBM_d_nbr_nan_traindrop` | **5.953** (+33.7% rel.) | P2 ST-GNNs: 6.833–11.281 (+14.8%–89.5% costlier) |
| **Ego Self-Projection ($W_{\text{ego}}$)** | `Hybrid_GCN/GAT_GRU` | **-55.3%** (GCN), **-30.0%** (GAT) cost | Eliminates spectral over-smoothing collapse |

---

## 5. Reproduction Environment & Instructions

Verified execution environment from `run_config_and_env.json`:

* **Hardware:** Google Colab with NVIDIA L4 GPU (AMP enabled on METR-LA)
* **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130`, LightGBM `4.6.0`, XGBoost `3.4.1`, CatBoost, NumPy `2.4.6`, Pandas `2.2.3`, SciPy `1.16.3`, scikit-learn `1.6.1`
* **Fixed Seeds:** SupplyGraph `{42, 102, 202, 302, 402}`, METR-LA `{42, 102, 202}`, Disruption `{1001, 1002, 1003, 1004, 1005}`

### How to Run

1. Open `SupplyGraph_METRLA_Empirical_StressTest_Refactored_(2).ipynb` in Google Colab with an L4 (or A100/T4) GPU runtime.
2. Mount Google Drive and verify `CONFIG["quick_run"] = False` for full production reproduction (or `True` for a fast smoke test).
3. Execute all cells sequentially from Phase 0 through Phase 12. The final cell runs automated integrity checks and prints:

   ```text
   [QC CSV & MASK PASS] All 13 artifacts verified on disk
   === FINAL PRODUCTION CERTIFICATION PASS (QUICK_RUN=False) ===
   ```

---

## 6. Citation & Contact

If you use this benchmark protocol or code in your research, please cite the manuscript:

```bibtex
@article{pradana2026stgnn,
  author  = {Pradana, Ikfan Putra Maesru Dwi},
  title   = {When Do Graph Neural Networks Beat Boosted Trees? An Empirical Cross-Scale Asymmetric-Cost and Disruption Stress-Test Study},
  year    = {2026},
  note    = {Under review; code available at \url{https://github.com/IkfanPutraMaesruDwiPradana/STGNN_Empirical_Refactored}}
}
```

**Corresponding Author:** Ikfan Putra Maesru Dwi Pradana (`ikfanputramaesrudwip@student.telkomuniversity.ac.id`), Data Science Study Program, Telkom University, Surabaya, Indonesia.