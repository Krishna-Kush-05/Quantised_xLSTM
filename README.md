---
title: Compression Lab
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.39.0
app_file: app.py
pinned: false
---


# 🔬 Compression Lab: xLSTM 25M Language Model Compression Benchmark

### Quantised_xLSTM

A single-page research story about what compression preserves, what changes, and how model size relates to device memory. It compares a small xLSTM reference with quantized, pruned, and mixed variants using stored evaluation results.

## What the page shows

The page follows the experiment in order:

1. **Hero:** calculated size reduction, perplexity change, and the smallest recorded variant.
2. **The problem:** variant sizes against indicative memory references.
3. **What we did:** the training, compression, evaluation, and recommendation pipeline.
4. **Did compression break the model?:** next-word predictions when local weights are available; otherwise recorded agreement, accuracy, and KL results. The page also compares precomputed text samples.
5. **Shrinking methods compared:** a Pareto view of FP16, GPTQ INT4, mixed precision, and SparseGPT 75%.
6. **Budget Advisor:** preset device budgets and a recommendation based on the recorded variant sizes and perplexities.
7. **What we proved / what we did not:** measured results, calculated estimates, and future device tests.
8. **Appendix:** heatmap, sensitivity analysis, claims, gate statistics, measurement tables, figures, and glossary.

## Simulation and measurement note

The main compression methods are **simulated in PyTorch**: model weights run as ordinary floating-point tensors. Model sizes are calculated from the compression settings, with selected estimates checked against real packed files. The CPU dynamic INT8 result is a separate reference measurement. The project did not measure latency, energy use, or battery impact on a phone or embedded board.

The app reports SparseGPT 75% test perplexity as **81.98 for the app's single-seed result**. The paper reports **81.80 as its three-seed mean**; these figures describe different evaluation summaries.

## Run the app

Install the listed dependencies and start Streamlit:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app works without model weights or internet access. It shows recorded metrics, precomputed text samples, the budget advisor, and analytic heatmap fallback. Live next-word prediction, optional live completion, and the inline heatmap example require the base checkpoint and all ten local variant checkpoints:

- `assets/base_nonblock.pt`
- `assets/variants/<variant-name>.pt`

The loader recognizes `WEIGHTS_REPO` for workflows that explicitly call `ensure_weights_available`; that helper can retrieve missing weights from Hugging Face. The Streamlit UI only enters live inference when all required local checkpoint files are present, so setting `WEIGHTS_REPO` alone does not make the UI download weights.

## Run tests

```bash
python -m unittest tests.smoke_test tests.test_ui_data
```

The tests cover the recorded assets, budget recommendations, heatmap fallback, decoding helpers, hero values, preset-budget behavior, and variant ordering.

---

**Quantised_xLSTM**
