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

**Compression Lab** is an interactive research dashboard and model evaluation suite for analyzing post-training quantization, structured/unstructured pruning, and mixed-precision strategies on a **25-million parameter Extended Long Short-Term Memory (xLSTM)** language model trained on WikiText-103.

The application allows examiners to inspect generated text completions, analyze token-level prediction damage heatmaps, explore compression Pareto frontiers, query an automated hardware budget advisor, and benchmark system throughput.

---

## ⚠️ Important Simulation Notice

> **SIMULATED COMPRESSION DISCLAIMER:**
> Compression is **simulated** in PyTorch: all model weights are stored and evaluated as ordinary floating-point numbers (`FP16`/`FP32`).
> - The reported model sizes are **calculated theoretical memory footprints** based on target quantization bitwidths (3-bit, 4-bit, 8-bit) and pruning bitmasks.
> - **No live inference speed-up may be claimed** on standard GPU/CPU hardware without dedicated bit-level assembly/tensor execution kernels.

---

## 🎯 Objectives & Research Highlights

1. **Quantization vs. Pruning Frontier:**
   - Uniform quantization (GPTQ, AWQ) systematically outperforms unstructured and semi-structured pruning across equivalent storage reduction factors.
   - At 4-bit quantization (~22.39 MB, 2.24× reduction), **GPTQ INT4** retains near-baseline perplexity (**38.13** vs baseline **37.65**), achieving **93.1% top-1 token agreement** with the uncompressed model.
   - In contrast, 75% pruning (**SparseGPT 75%** at 24.36 MB) causes severe linguistic degradation (PPL **81.98**), and **Wanda 75%** collapses to PPL **213.80**.

2. **Mixed-Precision Superiority:**
   - By identifying sensitive layer projections through empirical sensitivity analysis, our **Mixed-Precision variant** (`mixed_updown`: allocating 8-bit to `up` and `down` projections, and 4-bit to internal gates and representations) achieves **37.66 PPL** at **25.51 MB**—retaining 99.9% of FP16 fidelity at half the storage footprint.

3. **Compression vs. Training from Scratch:**
   - Compressing the 25M model to 22.4 MB (PPL 38.13) drastically outperforms training smaller architectures from scratch under identical parameter budgets (`small12` at 25.1 MB yields PPL 44.08; `small6` at 13.1 MB yields PPL 53.76).

4. **Component Robustness:**
   - Internal mLSTM gating mechanisms (`igate`, `fgate`) exhibit remarkable robustness to low-bit quantization, while feedforward `up` and output `down` projections are the most fragile bottlenecks.

---

## 🗂️ The 5 Application Tabs

Each tab begins with a plain-English, one-sentence explanation:

### 1. 🎮 Playground
> *Interactive text generation sandbox to compare how different quantization and pruning variants complete prompts compared to the uncompressed FP16 baseline.*
- Select prompt from pre-tokenized research prompts or input custom text (automatically truncated to 200 tokens to fit model context `ctx=256`).
- Multiselect up to 4 model variants to compare side-by-side.
- Hyperparameter controls for generation length (10–60 tokens), sampling temperature, and random seed.
- **Demo Mode**: Instant zero-latency loading of verified 60-token completions from `samples.json` across 8 canonical prompts.
- Displays theoretical size (MB), test perplexity, and same-word agreement percentage with FP16 alongside decoded completions.

### 2. 🌡️ Damage Heatmap
> *Visualize token-level compression damage by comparing the negative log-likelihood (NLL) of each token between a compressed variant and the FP16 baseline.*
- Evaluates per-token Negative Log-Likelihood (NLL) under FP16 and a selected compressed variant.
- Calculates $\Delta = \text{NLL}_{\text{variant}} - \text{NLL}_{\text{fp16}}$.
- Renders text with color-coded HTML spans:
  - **Red background ($\Delta > 0$):** Variant assigns lower probability (linguistic damage).
  - **Green background ($\Delta < 0$):** Variant assigns higher probability (local improvement).
  - Opacity is proportional to $|\Delta|$ (clipped at 2.0).
- Displays whole-passage perplexity for both models and hover tooltips showing exact token NLL values.

### 3. 📊 Results Explorer
> *Explore global trade-offs across quantization, pruning, and mixed-precision techniques with interactive charts, layer sensitivity analysis, and paper claim verifications.*
- **Interactive Plotly Pareto Scatter:** Calculated size (MB) vs. Test Perplexity (log scale), grouped by method family (`quantization`, `pruning`, `mixed`, `joint`), with baseline from-scratch models (`main25`, `small12`, `small6`) overlay line.
- **Layer & Component Sensitivity Charts:** Bar charts derived from `sens.jsonl` displaying $\Delta\text{PPL}$ degradation when individual linear projections or blocks are quantized/pruned.
- **Claims Verification Table:** Full audit table of research claims evaluated on xLSTM architectures from `claims_check.csv`.
- **Gate Activation Statistics:** Table of min/max/std gate pre-activations across all 7 layers from `gate_stats.csv`.
- **Published Research Figures Gallery:** High-resolution empirical curves and diagrams from `assets/figures/`.

### 4. 💡 Budget Advisor
> *Find the mathematically optimal model variant that maximizes linguistic fidelity within your target hardware storage constraint.*
- Interactive slider for edge/mobile device storage budget (15.0 MB to 55.0 MB).
- Recommends the variant with the lowest test perplexity satisfying $\text{Size}_{\text{MB}} \le \text{Budget}$.
- Identifies the top recommendation, percentage savings vs. FP16, and the next-best alternative.
- Gracefully alerts when no variant fits (e.g. at $< 20.03\text{ MB}$).
- Displays an all-variants eligibility table with status badges (`🏆 Top Pick`, `✅ Fits`, `❌ Exceeds Budget`).

### 5. 📏 Measurements
> *Comprehensive performance benchmark and system profiling across all 10 model variants, real bit-packed artifacts, and CPU dynamic quantization.*
- Comprehensive metrics table across all 10 variants (`ppl_test`, `ppl_ood`, `kl_vs_fp16`, `top1_agreement`, `top1_acc`, `top5_acc`, `judged_ppl`, `distinct2`, and GPU prefill/generation rates).
- Clear explanation of simulated execution rates.
- **Real Bit-Packed Verification:** Analysis of `packed_check.json` showing real serialized bit-packed models match analytic estimates within 0.2% without loss of perplexity.
- **CPU Dynamic INT8 Reference:** Profile from `dynamic_int8_cpu.json` demonstrating real 1.26× prefill acceleration with PyTorch dynamic INT8 quantization on CPU.
- **Glossary & Metric Definitions:** Expandable guide defining all statistical and system evaluation metrics.

---

## 📦 Model Variants Overview

| Variant Name | Display Label | Family | Theoretical Size | Test PPL | OOD PPL | Top-1 Agreement | Key Characteristics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `fp16` | FP16 baseline | Baseline | 50.09 MB | 37.65 | 1102.57 | 100.0% | Uncompressed reference model |
| `gptq_int8` | GPTQ INT8 | Quantization | 31.82 MB | 37.66 | 1103.43 | 99.58% | Second-order Hessian 8-bit quantization |
| `mixed_updown`| Mixed (up+down @8, rest @4) | Mixed | 25.51 MB | 37.66 | 1104.75 | 98.24% | Selective precision protecting vulnerable layers |
| `sparsegpt_75`| SparseGPT 75% | Pruning | 24.36 MB | 81.98 | 1795.12 | 68.42% | Second-order 75% unstructured sparsity |
| `wanda_75` | Wanda 75% | Pruning | 24.36 MB | 213.80 | 4128.50 | 45.10% | Activation-weighted 75% magnitude pruning |
| `gptq_int4` | GPTQ INT4 | Quantization | 22.39 MB | 38.14 | 1111.23 | 93.14% | Optimal 4-bit uniform compression |
| `awq_int4` | AWQ-lite INT4 | Quantization | 22.39 MB | 38.39 | 1132.83 | 92.45% | Activation-aware weight quantization |
| `gptq_int3` | GPTQ INT3 | Quantization | 20.03 MB | 39.98 | 1153.24 | 85.45% | Maximum compression (2.50× reduction) |
| `sparsegpt_50`| SparseGPT 50% | Pruning | 33.72 MB | 41.55 | 1240.10 | 88.12% | Second-order 50% unstructured sparsity |
| `wanda_50` | Wanda 50% | Pruning | 33.72 MB | 44.95 | 1380.20 | 82.50% | Activation-weighted 50% magnitude pruning |

---

## 🚀 Setup & Execution Instructions

### Local Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Krishna-Kush-05/Quantised_xLSTM.git
   cd Quantised_xLSTM
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate

   # Windows
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   Open your browser at `http://localhost:8501`.

### Deploying to Hugging Face Spaces or Streamlit Cloud

1. Push this repository to a Hugging Face Space (SDK: `Streamlit`, entrypoint: `app.py`) or Streamlit Community Cloud.
2. If large model weights in `assets/variants/` are stored in an external Hugging Face repository, specify the repo in the `WEIGHTS_REPO` environment variable (e.g. `WEIGHTS_REPO=my-org/xlstm-compression-weights`). The app will automatically synchronize missing checkpoint files via `huggingface_hub.snapshot_download`.

---

## 🧪 Running Automated Tests

Run the test suite to verify data files, budget advisor algorithms, and heatmap calculations:

```bash
python -m unittest tests/smoke_test.py -v
```

All acceptance tests verify:
- Budget advisor at **25.6 MB** returns `mixed_updown`.
- Budget advisor at **22.5 MB** returns `gptq_int4`.
- Budget advisor at **18.0 MB** correctly reports no variant fits.
- Heatmap generation logic functions across multi-sentence inputs.
- All 10 variants and evaluation records match expected schemas.

---

## ⚠️ Honest Limitations

1. **Simulated Speed:** Weights are unpacked as standard floating-point matrices in PyTorch; measuring generation speed on commodity hardware does not reflect custom low-bit ALU execution.
2. **Context Window:** The trained xLSTM architecture has a maximum sequence context window of 256 tokens (`ctx=256`). Inputs longer than 200 tokens are truncated to reserve headroom for autoregressive generation.
3. **Domain Specificity:** The base model was pre-trained on WikiText-103. While in-domain perplexity is ~37.65, out-of-domain perplexity on arbitrary web text is substantially higher (~1100), reflecting training set limitations rather than compression artifacts.

---

**Quantised_xLSTM**
