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

A guided five-tab research demo about what compression preserves, what changes, and how model size relates to device memory. It compares a small xLSTM reference with quantized, pruned, and mixed variants using recorded evaluation results and optional local inference.

## What the demo shows

The tabs are designed to stay compact and focus on interaction:

1. **Overview:** the device-memory problem, three calculated headline values, and the experiment flow.
2. **Shrink it yourself:** select a method and prompt, inspect recorded size, agreement, and confusion score, compare the interactive size-quality plot, and review stored text samples. Live next-word predictions require local checkpoints.
3. **See the damage:** token-level damage analysis requires local checkpoints. Without them, the app explains that the token map is unavailable and shows the recorded component-sensitivity results instead.
4. **Will it fit my device?:** choose a device budget and get the unchanged recommendation based on recorded size and quality metrics.
5. **Evidence:** measured packed-file and CPU reference results, calculated estimates, claims checks, and optional detail expanders.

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

The app works without model weights or internet access. Recorded metrics, precomputed text samples, the budget advisor, sensitivity results, claims, and measurement tables remain available. In this checkout, prompt-specific next-word probabilities and token-level damage are unavailable because the checkpoint files and recorded token-level data are absent. Live prediction and token-level analysis require the base checkpoint and all ten local variant checkpoints; the app does not download weights automatically:

- `assets/base_nonblock.pt`
- `assets/variants/<variant-name>.pt`

The loader recognizes `WEIGHTS_REPO` for workflows that explicitly call `ensure_weights_available`; that helper can retrieve missing weights from Hugging Face. The Streamlit UI only enters live inference when its required local checkpoint files are present, so setting `WEIGHTS_REPO` alone does not make the UI download weights.

## Run tests

```bash
python -m unittest tests.smoke_test tests.test_ui_data
```

The tests cover the recorded assets, budget recommendations, heatmap helpers, decoding helpers, calculated overview values, preset-budget behavior, variant ordering, and the five-tab no-weights state.

---

**Quantised_xLSTM**
