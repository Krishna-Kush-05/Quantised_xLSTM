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

# Compression Lab: xLSTM Language Model

### Quantised_xLSTM

An interactive research page for examining what model compression preserves, how it changes measured quality, and which recorded variants fit a device storage budget. The experiment uses a small xLSTM language model and compares its original form with quantized, pruned, and mixed-precision variants.

## Explore the experiment

The app is arranged as five tabs:

1. **Overview** — why model size matters for phones and embedded boards, the experiment flow, and three values calculated from the recorded variant data.
2. **Shrink it yourself** — select up to four methods, choose one of the prompts and runs from `samples.json`, and compare recorded completions, size, confusion score, and agreement. Changed words are highlighted against the original. Results appear after selecting **Compare methods**.
3. **See the damage** — compare recorded quality, agreement, top-five accuracy, size savings, sample text, and layer sensitivity. Sensitivity charts use `sens.jsonl`; the layer diagram and gate table use their recorded data.
4. **Will it fit my device?** — use the Budget Advisor to find the best recorded variant under a storage limit.
5. **Evidence** — review the measured, calculated, and not-yet-measured results, with detailed tables, packed-file checks, claims, and figures in expanders.

## What we measured and what we did not

Compression is **simulated in PyTorch**: the compressed variants are represented as ordinary floating-point tensors. Variant sizes are calculated from the recorded compression settings, with selected estimates checked against real packed files. Perplexity, agreement, and the CPU INT8 reference come from recorded experiment results.

The experiment did **not** measure latency, energy use, or battery impact on a phone or embedded board. Device fit is an estimate based on the recorded model size and the selected storage budget.

SparseGPT 75% test perplexity is **81.98 for the app's single-seed result**. The paper reports **81.80 as a three-seed mean**; these are different evaluation summaries.

## Run locally

Python 3 and the packages listed in `requirements.txt` are needed. From the repository root:

```bash
python -m venv .venv
```

Activate the environment and install the project requirements:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

Start the app:

```bash
streamlit run app.py
```

## Running without checkpoints

The app starts without model weights and does not require internet access. Recorded metrics, prompt samples, text comparisons, sensitivity results, budget recommendations, claims, and measurement tables remain usable.

Live next-word prediction and token-level comparison require the base checkpoint and every variant checkpoint to be present locally:

```text
assets/base_nonblock.pt
assets/variants/<variant-name>.pt
```

If checkpoints are missing, the app does not invent predictions or token scores. The live token-level comparison is only attempted after the required files are present and load successfully.

`WEIGHTS_REPO` is recognized by the optional `ensure_weights_available` helper for workflows that explicitly call it. The Streamlit interface does not download checkpoints automatically; setting `WEIGHTS_REPO` alone does not enable live inference.

## Tests

Run the smoke and UI data tests from the repository root:

```bash
python -m unittest tests.smoke_test tests.test_ui_data
```

The tests cover recorded assets, the unchanged budget recommendation logic, decoding helpers, headline values, prompt matching, click-to-run comparisons, damage results, and the no-checkpoint interface.

## Project files

- `app.py` — Streamlit interface and recorded-data presentation.
- `src/` — model loading, decoding, and evaluation helpers.
- `assets/` — experiment results, prompt samples, sensitivity and gate records, and paper figures. Treat these files as research inputs.
- `assets_ui/style.css` — local application styling.

---

**Quantised_xLSTM**
