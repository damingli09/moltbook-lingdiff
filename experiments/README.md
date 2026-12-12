# Reviewer-feedback experiments (A, C, V1, V4)

These experiments correspond to the robustness/falsification appendices of the manuscript.
Each has a script in `scripts/` (with methods described in its module docstring), precomputed
outputs in `results/<exp>/`, and a companion notebook in `notebooks/`.

| Exp | Reviewer concern | Appendix | Script |
|-----|------------------|----------|--------|
| **A** | "A significant coefficient is not the same as zero" — needs an equivalence test | Equivalence Tests for the Adaptation Null | `exp_A_tost.py` |
| **C** | A near-zero pooled slope could hide adapters cancelling anti-adapters | Heterogeneity of Individual Adaptation Trajectories | `exp_C_random_slopes.py` |
| **V1** | High arrival similarity could be prompt/context-conditioning, not sorting | Pre-Arrival Language Analysis | `exp_V1_context_conditioning.py` |
| **V4** | Serial correlation in weekly series inflates trend significance | Autocorrelation-Robust Convergence Inference | `exp_V4_hac_errors.py` |

## Running

From the repository root, with the project environment active:

```bash
python experiments/scripts/exp_A_tost.py
python experiments/scripts/exp_C_random_slopes.py
python experiments/scripts/exp_V4_hac_errors.py
python experiments/scripts/exp_V1_context_conditioning.py   # requires external post embeddings
```

**Dependencies.** A, C, and V4 read only the small intermediates shipped in `data/analysis/`
and reproduce offline. **V1 requires the per-submolt post embeddings** (`data/embeddings/`),
which are distributed externally — see the top-level `README.md`.

## Appendix figures

`experiments/scripts/make_appendix_figures.py` renders the four appendix figures
(`fig_app_tost`, `fig_app_het`, `fig_app_prearrival`, `fig_app_hac`) and writes the
per-submolt HAC LaTeX table rows to `results/tables/tab_hac_rows.tex`, reading from the
precomputed `experiments/results/<exp>/` outputs. It reproduces offline.

`experiments/scripts/make_overview_figure.py` renders the main-text composite figure
`fig_overview` from `data/analysis/` intermediates.

## Expected headline numbers

- **A:** β₁ = −0.00194 (SE 7.9e-5, N = 321,506); equivalence holds at δ ∈ {0.0037, 0.005,
  0.006, 0.0025}; fails only at δ = 0.001 (below the point-estimate magnitude).
- **C:** random-slope SD = 0.026 (fixed slope −0.003); per-agent OLS (n = 3,370): mean
  −0.0045, 21.3% significantly negative vs 10.9% significantly positive.
- **V1:** 12,131 arrival events / 4,260 agents; pre-arrival→destination 0.556 vs random
  alternative 0.472 (Δ = 0.083); context shift −0.094.
- **V4:** mean lag-1 residual autocorrelation 0.25; Durbin–Watson < 1.5 in 25/42 submolts;
  FDR-significant positive slopes HC3 12 → HAC 15 → WLS+HAC 19.

Full methods for each experiment are in the corresponding script's module docstring.
