"""
app.py - Compression Lab: xLSTM 25M Language Model Compression Benchmark.
Streamlit application comparing 10 model variants across Quantization, Pruning, and Mixed-Precision.
"""
import os
import sys
import json
import csv
import html
from typing import Dict, Any, List, Optional

import streamlit as st

# Optional external imports with fallback handling
try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:
    px = None
    go = None

try:
    import torch
except ImportError:
    torch = None

# Internal modules
from src.loader import (
    ORDERED_VARIANT_NAMES,
    load_variants_dict,
    load_samples_json,
    load_model_config,
    load_sens_jsonl,
    load_packed_check,
    load_dynamic_int8_cpu,
    get_tokenizer,
    encode_prompt_ids,
    load_variant,
)
from src.metrics import (
    generate_heatmap_tokens,
    render_heatmap_html,
    recommend_variant,
    METRIC_DEFINITIONS,
)

# -----------------------------------------------------------------------------
# App Configuration & Custom Light Theme Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Compression Lab | xLSTM 25M",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom light modern UI CSS
st.markdown("""
<style>
    /* Main container clean spacing */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }
    /* Tab intro statement */
    .tab-intro {
        font-size: 1.05rem;
        color: #334155;
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
        padding: 10px 16px;
        border-radius: 6px;
        margin-bottom: 20px;
        line-height: 1.5;
    }
    /* Cards and metric panels */
    .variant-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        transition: transform 0.15s ease;
    }
    .variant-card:hover {
        border-color: #cbd5e1;
        box-shadow: 0 3px 6px rgba(0,0,0,0.08);
    }
    .badge-quant {
        background-color: #dbeafe;
        color: #1e40af;
        padding: 3px 8px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-prune {
        background-color: #fce7f3;
        color: #9d174d;
        padding: 3px 8px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-mixed {
        background-color: #dcfce7;
        color: #166534;
        padding: 3px 8px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-baseline {
        background-color: #f1f5f9;
        color: #475569;
        padding: 3px 8px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Data Loading Helpers
# -----------------------------------------------------------------------------
@st.cache_data
def get_all_results_df():
    path = "assets/all_results_summary.csv"
    if os.path.exists(path):
        if pd is not None:
            return pd.read_csv(path)
        with open(path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return None

@st.cache_data
def get_claims_check_df():
    path = "assets/claims_check.csv"
    if os.path.exists(path):
        if pd is not None:
            return pd.read_csv(path)
        with open(path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return None

@st.cache_data
def get_small_models_df():
    path = "assets/small_models.csv"
    if os.path.exists(path):
        if pd is not None:
            return pd.read_csv(path)
        with open(path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return None

@st.cache_data
def get_gate_stats_df():
    path = "assets/gate_stats.csv"
    if os.path.exists(path):
        if pd is not None:
            return pd.read_csv(path)
        with open(path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    return None


variants_dict = load_variants_dict("assets")
samples_data = load_samples_json("assets")
model_config = load_model_config("assets")
sample_prompts = model_config.get("prompts", [
    "The history of the city",
    "In 1990 , the",
    "The river flows",
    "The government announced",
    "The album was released",
    "During the war ,",
    "The species is found",
    "The university was founded"
])

def local_weights_available():
    """Return whether every checkpoint required for local inference is present."""
    return (
        os.path.isfile(os.path.join("assets", "base_nonblock.pt"))
        and all(os.path.isfile(os.path.join("assets", "variants", f"{name}.pt")) for name in ORDERED_VARIANT_NAMES)
    )

def render_playground():
    st.markdown(
        '<div class="tab-intro">'
        'Interactive text generation sandbox to compare how different quantization and pruning variants complete prompts compared to the uncompressed FP16 baseline.'
        '</div>',
        unsafe_allow_html=True
    )

    col_ctrl1, col_ctrl2 = st.columns([3, 2])

    with col_ctrl1:
        # Prompt selection or manual input
        prompt_mode = st.radio(
            "Select Prompt Source",
            ["Preset Research Prompts", "Custom Input Text"],
            horizontal=True,
            index=0
        )
        if prompt_mode == "Preset Research Prompts":
            prompt_input = st.selectbox(
                "Choose Stored Prompt",
                sample_prompts,
                index=0
            )
        else:
            prompt_input = st.text_area(
                "Enter Prompt Text",
                value="The history of the city",
                height=100,
                help="Prompt will be truncated to 200 tokens (model context window is 256)."
            )

    with col_ctrl2:
        demo_mode = st.checkbox(
            "⚡ Demo mode (instant precomputed completions from samples.json)",
            value=True,
            help="Instantly loads verified 60-token generations for the 8 research prompts and seeds 0/1."
        )

        variant_options = [k for k in ORDERED_VARIANT_NAMES if k in variants_dict]
        default_variants = [v for v in ["fp16", "gptq_int4", "sparsegpt_75"] if v in variant_options]

        selected_variants = st.multiselect(
            "Select Variants to Compare (max 4)",
            options=variant_options,
            default=default_variants,
            max_selections=4,
            format_func=lambda x: f"{variants_dict[x]['label']} ({variants_dict[x]['size_mb']:.1f} MB)"
        )

    # Generation Hyperparameter Sliders
    col_sl1, col_sl2, col_sl3 = st.columns(3)
    with col_sl1:
        n_new = st.slider("New Tokens to Generate", min_value=10, max_value=60, value=40, step=5)
    with col_sl2:
        temperature = st.slider("Sampling Temperature", min_value=0.1, max_value=1.5, value=0.8, step=0.05)
    with col_sl3:
        seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=0, step=1)

    btn_generate = st.button("🚀 Generate Completions", type="primary", use_container_width=True)

    if btn_generate or st.session_state.get("has_run_gen", False):
        st.session_state["has_run_gen"] = True

        if not prompt_input.strip():
            st.error("Please enter a non-empty prompt.")
        elif not selected_variants:
            st.warning("Please select at least one variant to inspect.")
        else:
            tokenizer = get_tokenizer("assets")
            input_ids = encode_prompt_ids(tokenizer, prompt_input, max_tokens=200)

            # Check if input was truncated
            raw_ids = tokenizer.encode(prompt_input).ids if hasattr(tokenizer.encode(prompt_input), "ids") else []
            if len(raw_ids) > 200:
                st.info(f"Input prompt was truncated from {len(raw_ids)} tokens to 200 tokens to fit model context (ctx=256).")

            completions = {}
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            for idx, var_name in enumerate(selected_variants):
                status_text.text(f"Processing variant {idx+1}/{len(selected_variants)}: {variants_dict[var_name]['label']}...")
                progress_bar.progress((idx) / len(selected_variants))

                text_out = ""
                # Check if demo mode can provide precomputed completion
                used_demo = False
                if demo_mode:
                    seed_str = str(seed if seed in [0, 1] else 0)
                    # Match prompt
                    cleaned_prompt = prompt_input.strip()
                    if var_name in samples_data and cleaned_prompt in samples_data[var_name]:
                        sample_obj = samples_data[var_name][cleaned_prompt]
                        text_out = sample_obj.get(seed_str, sample_obj.get("0", ""))
                        used_demo = True
                    elif var_name in samples_data:
                        # Fallback to closest prompt if slightly modified
                        for p_key in samples_data[var_name]:
                            if p_key.lower().startswith(cleaned_prompt[:15].lower()):
                                text_out = samples_data[var_name][p_key].get(seed_str, "")
                                used_demo = True
                                break

                # Live generation if torch is available and not satisfied by demo mode
                if not used_demo:
                    if torch is not None and local_weights_available():
                        try:
                            from src.model import generate as live_generate
                            model = load_variant(var_name, "assets")
                            torch.manual_seed(seed)
                            idx_tensor = torch.tensor([input_ids], dtype=torch.long)
                            gen_out = live_generate(
                                model=model,
                                idx=idx_tensor,
                                n_new=n_new,
                                device=torch.device("cpu"),
                                temperature=temperature,
                                top_k=40
                            )
                            new_ids = gen_out[0].tolist()
                            text_out = tokenizer.decode(new_ids)
                        except Exception:
                            st.info("Live model weights are unavailable. Showing the precomputed demo output where available.")
                            text_out = "[Live weights are unavailable for this prompt. Enable Demo mode for precomputed outputs.]"
                    else:
                        st.info("Local model weights are unavailable. Use Demo mode to view precomputed completions.")
                        text_out = "[No precomputed completion matches this prompt, and local model weights are unavailable.]"

                completions[var_name] = text_out

            progress_bar.progress(1.0)
            status_text.text("Generation complete!")

            # Side-by-side rendering in columns
            cols = st.columns(len(selected_variants))
            for i, var_name in enumerate(selected_variants):
                v_meta = variants_dict[var_name]
                family = v_meta.get("family", "quantization")
                badge_class = f"badge-{family}" if family in ["quant", "prune", "mixed", "baseline"] else "badge-quant"

                with cols[i]:
                    st.markdown(f"""
                    <div class="variant-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                            <h4 style="margin:0; font-size:1.1rem; color:#0f172a;">{v_meta['label']}</h4>
                            <span class="{badge_class}">{family.upper()}</span>
                        </div>
                        <div style="font-size:0.85rem; color:#475569; margin-bottom:12px; line-height:1.6;">
                            📦 <strong>Size:</strong> {v_meta['size_mb']:.2f} MB<br/>
                            📉 <strong>Test PPL:</strong> {v_meta['ppl_test']:.2f}<br/>
                            🤝 <strong>Agreement w/ FP16:</strong> {v_meta.get('top1_agreement', 0.0):.1f}%
                        </div>
                        <hr style="margin:8px 0; border:0; border-top:1px solid #f1f5f9;"/>
                        <div style="font-size:0.92rem; line-height:1.6; color:#1e293b; background-color:#f8fafc; padding:10px; border-radius:6px; min-height:140px; font-family:serif;">
                            {html.escape(completions.get(var_name, ''))}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)


def render_heatmap():
    st.markdown(
        '<div class="tab-intro">'
        'Visualize token-level compression damage by comparing the negative log-likelihood (NLL) of each token between a compressed variant and the FP16 baseline.'
        '</div>',
        unsafe_allow_html=True
    )

    default_heatmap_text = (
        "The history of the city began in the early seventeenth century with the establishment of a trading post along the river. "
        "As commerce expanded rapidly across the region, new manufacturing facilities and railway terminals were constructed. "
        "Today, the municipal government preserves these historic brick warehouses alongside modern research institutes."
    )

    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        heatmap_text = st.text_area(
            "Input Text for Token-Level Damage Analysis",
            value=default_heatmap_text,
            height=110
        )
    with col_h2:
        compare_options = [k for k in ORDERED_VARIANT_NAMES if k != "fp16" and k in variants_dict]
        chosen_variant = st.selectbox(
            "Compare Variant vs FP16",
            options=compare_options,
            index=compare_options.index("gptq_int4") if "gptq_int4" in compare_options else 0,
            format_func=lambda x: f"{variants_dict[x]['label']} ({variants_dict[x]['size_mb']:.1f} MB)"
        )
        btn_calc_heatmap = st.button("🔍 Analyze Damage", type="primary", use_container_width=True)

    if btn_calc_heatmap or st.session_state.get("heatmap_done", True):
        st.session_state["heatmap_done"] = True
        tokenizer = get_tokenizer("assets")

        fp16_m = None
        var_m = None
        if torch is not None and local_weights_available():
            try:
                fp16_m = load_variant("fp16", "assets")
                var_m = load_variant(chosen_variant, "assets")
            except Exception:
                st.info("Live heatmap inference is unavailable. Showing the analytic fallback from the recorded variant metrics.")
                fp16_m = None
                var_m = None
        else:
            st.info("Local model weights are unavailable. Showing the analytic fallback from the recorded variant metrics.")

        heatmap_results = generate_heatmap_tokens(
            tokenizer=tokenizer,
            text=heatmap_text,
            fp16_model=fp16_m,
            var_model=var_m,
            variant_name=chosen_variant,
            variant_meta=variants_dict.get(chosen_variant),
            fp16_meta=variants_dict.get("fp16")
        )

        # Perplexity & Delta Metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("FP16 Text PPL", f"{heatmap_results['ppl_fp16']:.2f}")
        m2.metric(f"{variants_dict[chosen_variant]['label']} PPL", f"{heatmap_results['ppl_var']:.2f}")
        ppl_diff = heatmap_results['ppl_var'] - heatmap_results['ppl_fp16']
        m3.metric("PPL Gap (Δ)", f"{ppl_diff:+.2f}", delta=f"{ppl_diff:+.2f}", delta_color="inverse")
        m4.metric("Mean Token NLL Δ", f"{heatmap_results['mean_delta']:+.3f}")

        # Visual Legend
        st.markdown("""
        <div style="display:flex; gap:16px; align-items:center; margin: 12px 0 8px 0; font-size:0.85rem; color:#475569;">
            <strong>Legend:</strong>
            <span style="background-color:rgba(239, 68, 68, 0.7); color:#fff; padding:2px 8px; border-radius:4px; font-weight:600;">Red (Δ > 0)</span> Variant assigns lower probability (Damaged)
            <span style="background-color:rgba(34, 197, 94, 0.7); color:#fff; padding:2px 8px; border-radius:4px; font-weight:600;">Green (Δ < 0)</span> Variant assigns higher probability (Improved)
            <span>Opacity ∝ |Δ| (clipped at 2.0). Hover over any token to inspect exact NLL.</span>
        </div>
        """, unsafe_allow_html=True)

        # Render HTML Heatmap
        rendered_html = render_heatmap_html(heatmap_results)
        st.markdown(rendered_html, unsafe_allow_html=True)


def render_results():
    st.markdown(
        '<div class="tab-intro">'
        'Explore global trade-offs across quantization, pruning, and mixed-precision techniques with interactive charts, layer sensitivity analysis, and paper claim verifications.'
        '</div>',
        unsafe_allow_html=True
    )

    variant_rows = [
        {"name": name, "label": meta["label"], "family": meta["family"],
         "size_mb": meta["size_mb"], "ppl_test": meta["ppl_test"],
         "ppl_ood": meta.get("ppl_ood")}
        for name, meta in variants_dict.items()
    ]
    variant_df = pd.DataFrame(variant_rows) if pd is not None else None
    small_df = get_small_models_df()

    st.subheader("Pareto Frontier: Model Size vs Test Perplexity")
    if px is not None and variant_df is not None:
        fig_scatter = px.scatter(
            variant_df,
            x="size_mb",
            y="ppl_test",
            color="family",
            hover_name="label",
            hover_data={"size_mb": ":.2f", "ppl_test": ":.2f", "ppl_ood": ":.1f"},
            log_y=True,
            title="Compression Pareto Frontier (WikiText-103 Test PPL vs Theoretical Size in MB)",
            labels={"size_mb": "Calculated Size (MB)", "ppl_test": "Test Perplexity (log scale)", "family": "Technique"},
            template="plotly_white",
            height=460,
        )

        # Add from-scratch models benchmark line
        if small_df is not None:
            fig_scatter.add_trace(go.Scatter(
                x=small_df["size_mb_fp16"],
                y=small_df["ppl_test"],
                mode="lines+markers+text",
                name="Trained from Scratch (main25, small12, small6)",
                text=small_df["run"],
                textposition="top right",
                line=dict(color="#dc2626", dash="dot", width=2),
                marker=dict(size=10, symbol="diamond", color="#dc2626")
            ))

        fig_scatter.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_scatter, use_container_width=True)
    elif variant_df is not None:
        st.dataframe(variant_df)

    st.markdown("---")


def render_sensitivity():
    st.subheader("Layer & Component Sensitivity Analysis (sens.jsonl)")
    st.caption("Quantifies the vulnerability of individual xLSTM projection weights and layer blocks under the recorded quantization and pruning methods.")

    sens_records = load_sens_jsonl("assets")
    if sens_records:
        base_ppl = variants_dict["fp16"]["ppl_test"]
        comp_records = [r for r in sens_records if r.get("kind") == "component" and r.get("test") in ["GPTQ INT4", "SparseGPT 50%"]]
        layer_records = [r for r in sens_records if r.get("kind") == "layer" and r.get("test") in ["GPTQ INT4", "SparseGPT 50%"]]
        col_s1, col_s2 = st.columns(2)

        with col_s1:
            if px is not None and comp_records and pd is not None:
                c_df = pd.DataFrame(comp_records)
                c_df["delta_ppl"] = c_df["ppl_test"] - base_ppl
                fig_comp = px.bar(c_df, x="target", y="delta_ppl", color="test", barmode="group",
                                  title="Component Sensitivity: Δ Test PPL over Baseline",
                                  labels={"target": "Projection Component", "delta_ppl": "Δ PPL (Increase vs FP16)", "test": "Method"},
                                  template="plotly_white", height=360)
                st.plotly_chart(fig_comp, use_container_width=True)
            else:
                st.write("Component records:", comp_records[:4])

        with col_s2:
            if px is not None and layer_records and pd is not None:
                l_df = pd.DataFrame(layer_records)
                l_df["delta_ppl"] = l_df["ppl_test"] - base_ppl
                l_df["target_block"] = "Block " + l_df["target"].astype(str)
                fig_layer = px.bar(l_df, x="target_block", y="delta_ppl", color="test", barmode="group",
                                   title="Layer Block Sensitivity: Δ Test PPL over Baseline",
                                   labels={"target_block": "xLSTM Block", "delta_ppl": "Δ PPL (Increase vs FP16)", "test": "Method"},
                                   template="plotly_white", height=360)
                st.plotly_chart(fig_layer, use_container_width=True)
            else:
                st.write("Layer records:", layer_records[:4])


def render_claims_table():
    st.subheader("Verification of Research Claims (claims_check.csv)")
    claims_df = get_claims_check_df()
    if claims_df is not None:
        if pd is not None and isinstance(claims_df, pd.DataFrame):
            st.dataframe(
                claims_df,
                column_config={
                    "our_xlstm_result": st.column_config.TextColumn(
                        "xLSTM Result",
                        help="Whether our xLSTM experiments support the published Transformer hypothesis"
                    ),
                    "evidence": st.column_config.TextColumn("Experimental Evidence", width="large")
                },
                use_container_width=True
            )
        else:
            st.table(claims_df)


def render_gate_stats():
    st.subheader("Gate Activation Statistics (gate_stats.csv)")
    gate_df = get_gate_stats_df()
    if gate_df is not None:
        if pd is not None and isinstance(gate_df, pd.DataFrame):
            st.dataframe(gate_df, use_container_width=True)
        else:
            st.table(gate_df)


def render_figures_gallery():
    st.subheader("Published Research Figures (assets/figures)")
    fig_dir = "assets/figures"
    if os.path.exists(fig_dir):
        fig_files = [f for f in sorted(os.listdir(fig_dir)) if f.endswith(".png")]
        for f_name in fig_files:
            st.image(os.path.join(fig_dir, f_name), caption=f"Figure: {f_name}")


def render_budget_advisor():
    st.markdown(
        '<div class="tab-intro">'
        'Find the mathematically optimal model variant that maximizes linguistic fidelity within your target hardware storage constraint.'
        '</div>',
        unsafe_allow_html=True
    )

    budget_mb = st.slider(
        "Select Hardware Storage Budget (MB)",
        min_value=15.0,
        max_value=55.0,
        value=25.0,
        step=0.1,
        help="Target storage budget on edge device or mobile RAM."
    )

    best_v, second_v, eligible_list = recommend_variant(budget_mb, variants_dict)

    if best_v is None:
        smallest_variant = min(variants_dict.values(), key=lambda variant: variant["size_mb"])
        st.info(
            f"No variant fits within a {budget_mb:.1f} MB budget. "
            f"The smallest available variant is {smallest_variant['label']} at "
            f"{smallest_variant['size_mb']:.2f} MB."
        )
    else:
        # Highlights
        fp16_size = variants_dict["fp16"]["size_mb"]
        savings = (1.0 - (best_v["size_mb"] / fp16_size)) * 100

        st.success(
            f"🎯 **Optimal Recommendation: {best_v['label']}** ({best_v['size_mb']:.2f} MB, Test PPL {best_v['ppl_test']:.2f})"
        )

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown(f"""
            <div class="variant-card" style="border-left: 4px solid #10b981;">
                <h4 style="margin:0 0 10px 0; color:#047857;">🏆 Top Pick: {best_v['label']}</h4>
                <div style="line-height:1.8; color:#1e293b; font-size:0.92rem;">
                    • <strong>Family:</strong> {best_v.get('family', 'quantization').capitalize()}<br/>
                    • <strong>Theoretical Size:</strong> {best_v['size_mb']:.2f} MB (<strong>{savings:.1f}% storage reduction</strong> vs FP16)<br/>
                    • <strong>Test Perplexity:</strong> {best_v['ppl_test']:.2f} (only {best_v['ppl_test'] - variants_dict["fp16"]["ppl_test"]:+.2f} vs FP16 baseline)<br/>
                    • <strong>Agreement w/ FP16:</strong> {best_v.get('top1_agreement', 0.0):.1f}% identical next-token picks<br/>
                    • <strong>KL Divergence:</strong> {best_v.get('kl_vs_fp16', 0.0):.4f}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_b2:
            if second_v is not None:
                sec_savings = (1.0 - (second_v["size_mb"] / fp16_size)) * 100
                st.markdown(f"""
                <div class="variant-card" style="border-left: 4px solid #64748b;">
                    <h4 style="margin:0 0 10px 0; color:#334155;">🥈 Next-Best Alternative: {second_v['label']}</h4>
                    <div style="line-height:1.8; color:#1e293b; font-size:0.92rem;">
                        • <strong>Family:</strong> {second_v.get('family', 'quantization').capitalize()}<br/>
                        • <strong>Theoretical Size:</strong> {second_v['size_mb']:.2f} MB ({sec_savings:.1f}% reduction)<br/>
                        • <strong>Test Perplexity:</strong> {second_v['ppl_test']:.2f} (Δ = {second_v['ppl_test'] - best_v['ppl_test']:+.2f} PPL vs Top Pick)<br/>
                        • <strong>Agreement w/ FP16:</strong> {second_v.get('top1_agreement', 0.0):.1f}%<br/>
                        • <strong>KL Divergence:</strong> {second_v.get('kl_vs_fp16', 0.0):.4f}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("No secondary alternative fits within this budget.")

    # All Variants Eligibility Table
    st.subheader(f"All Variants Evaluated Against {budget_mb:.1f} MB Budget")
    table_rows = []
    for vname in ORDERED_VARIANT_NAMES:
        if vname not in variants_dict:
            continue
        v = variants_dict[vname]
        fits = v["size_mb"] <= budget_mb
        is_rec = (best_v is not None and v["name"] == best_v["name"])
        table_rows.append({
            "Status": "🏆 Top Pick" if is_rec else ("✅ Fits" if fits else "❌ Exceeds Budget"),
            "Variant": v["label"],
            "Family": v.get("family", "").upper(),
            "Size (MB)": f"{v['size_mb']:.2f}",
            "Test PPL": f"{v['ppl_test']:.2f}",
            "OOD PPL": f"{v.get('ppl_ood', 0.0):.1f}",
            "Top-1 Agreement": f"{v.get('top1_agreement', 0.0):.1f}%",
            "KL vs FP16": f"{v.get('kl_vs_fp16', 0.0):.4f}",
        })

    if pd is not None:
        t_df = pd.DataFrame(table_rows)
        st.dataframe(t_df, use_container_width=True)
    else:
        st.table(table_rows)


def render_measurements():
    st.markdown(
        '<div class="tab-intro">'
        'Comprehensive performance benchmark and system profiling across all 10 model variants, real bit-packed artifacts, and CPU dynamic quantization.'
        '</div>',
        unsafe_allow_html=True
    )

    # Note about simulated speeds
    st.info(
        "The main PyTorch variants simulate compression using ordinary floating-point matrices. Their GPU timing records do not measure execution with compressed hardware kernels."
    )

    st.subheader("1. Comprehensive Metrics Table Across All 10 Variants")
    meas_rows = []
    for vname in ORDERED_VARIANT_NAMES:
        if vname not in variants_dict:
            continue
        v = variants_dict[vname]
        gpu_info = v.get("gpu", {})
        meas_rows.append({
            "Variant": v["label"],
            "Family": v.get("family", "").upper(),
            "Calculated MB": f"{v['size_mb']:.2f}",
            "Test PPL": f"{v['ppl_test']:.2f}",
            "OOD PPL": f"{v.get('ppl_ood', 0.0):.1f}",
            "KL vs FP16": f"{v.get('kl_vs_fp16', 0.0):.4f}",
            "Top-1 Agreement": f"{v.get('top1_agreement', 0.0):.1f}%",
            "Top-1 Acc": f"{v.get('top1_acc', 0.0):.2f}%",
            "Top-5 Acc": f"{v.get('top5_acc', 0.0):.2f}%",
            "Judged PPL": f"{v.get('judged_ppl', 0.0):.2f}",
            "Distinct-2": f"{v.get('distinct2', 0.0):.3f}",
            "GPU Prefill (ms)": f"{gpu_info.get('prefill_ms', 0.0):.1f}",
            "GPU Gen (tok/s)": f"{gpu_info.get('gen_tok_s', 0.0):.1f}",
        })

    if pd is not None:
        meas_df = pd.DataFrame(meas_rows)
        st.dataframe(meas_df, use_container_width=True)
    else:
        st.table(meas_rows)

    st.markdown("---")

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.subheader("2. Real Bit-Packed File Sizes (packed_check.json)")
        st.caption("Verification that actual serialized bit-packed model files match theoretical calculations within 0.2% without loss of perplexity.")
        packed_data = load_packed_check("assets")
        if packed_data:
            p_rows = []
            for k, val in packed_data.items():
                p_rows.append({
                    "Variant": variants_dict.get(k, {}).get("label", k),
                    "Packed File (MB)": f"{val.get('packed_file_mb', 0.0):.2f}",
                    "Analytic Size (MB)": f"{val.get('analytic_mb', 0.0):.2f}",
                    "PPL in Memory": f"{val.get('ppl_in_memory', 0.0):.3f}",
                    "PPL from Packed File": f"{val.get('ppl_from_packed_file', 0.0):.3f}",
                })
            if pd is not None:
                st.dataframe(pd.DataFrame(p_rows), use_container_width=True)
            else:
                st.table(p_rows)

    with col_m2:
        st.subheader("3. Real CPU Dynamic INT8 Reference (dynamic_int8_cpu.json)")
        st.caption("⚠️ **Reference Benchmark Only** (evaluated with torch.ao.quantization.quantize_dynamic on CPU; not one of our 10 trained variants).")
        dyn_data = load_dynamic_int8_cpu("assets")
        if dyn_data:
            st.markdown(f"""
            <div class="variant-card">
                <div style="line-height:1.8; font-size:0.9rem; color:#1e293b;">
                    • <strong>FP32 Baseline Size:</strong> {dyn_data.get('size_fp32_mb', 0.0):.2f} MB (PPL: {dyn_data.get('ppl_fp32_200w', 0.0):.2f})<br/>
                    • <strong>Dynamic INT8 Size:</strong> {dyn_data.get('size_int8_mb', 0.0):.2f} MB (PPL: {dyn_data.get('ppl_int8_200w', 0.0):.2f})<br/>
                    • <strong>Storage Savings:</strong> {(1.0 - dyn_data.get('size_int8_mb', 1)/dyn_data.get('size_fp32_mb', 1))*100:.1f}% reduction<br/>
                    • <strong>Prefill Speedup on CPU:</strong> <strong>{dyn_data.get('prefill_speedup', 1.0):.2f}x</strong> ({dyn_data.get('fp32',{}).get('prefill_ms',0):.1f}ms → {dyn_data.get('int8_dynamic',{}).get('prefill_ms',0):.1f}ms)<br/>
                    • <strong>Generation Decoding Speedup:</strong> {dyn_data.get('gen_speedup', 1.0):.2f}x
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")





def section(number, title, plain_english_sentence):
    """Render a numbered section heading and its plain-English introduction."""
    st.header(f"{number}. {title}")
    st.write(plain_english_sentence)


# -----------------------------------------------------------------------------
# Single-page research story
# -----------------------------------------------------------------------------
st.title("🔬 Compression Lab: xLSTM Language Model")
st.write("A research demo showing how compression changes model size and language-model quality.")

with st.container():
    section(1, "Hero", "A research demo showing how compression changes model size and language-model quality.")
    st.subheader("At a glance")
    fp16_variant = variants_dict["fp16"]
    mixed_variant = variants_dict["mixed_updown"]
    smallest_variant = min(variants_dict.values(), key=lambda variant: variant["size_mb"])
    size_reduction = (1 - mixed_variant["size_mb"] / fp16_variant["size_mb"]) * 100
    ppl_change = (mixed_variant["ppl_test"] / fp16_variant["ppl_test"] - 1) * 100
    stat1, stat2, stat3 = st.columns(3)
    stat1.metric("Mixed size reduction vs FP16", f"{size_reduction:.1f}%")
    stat2.metric("Mixed PPL change vs FP16", f"{ppl_change:+.2f}%")
    stat3.metric("Smallest variant size", f"{smallest_variant['size_mb']:.2f} MB")

with st.container():
    section(2, "The problem", "Phones and embedded boards have tight storage and memory budgets, so model size can determine where a language model can run.")
    st.write("A smaller file can make deployment possible, but compression can also reduce prediction quality. The useful question is how much quality is retained at each size.")

with st.container():
    section(3, "What we did", "We compared a full-precision reference with quantized, pruned, and mixed-precision variants using the same evaluation records.")
    steps = st.columns(4)
    steps[0].markdown("**Choose a method**\n\nQuantization, pruning, or a mix.")
    steps[1].markdown("**Calculate storage**\n\nEstimate each variant from its recorded representation.")
    steps[2].markdown("**Evaluate quality**\n\nRead test perplexity and agreement measurements.")
    steps[3].markdown("**Compare trade-offs**\n\nReview size against quality and sensitivity evidence.")

with st.container():
    section(4, "Did compression break the model?", "Compare precomputed completions for the FP16 reference and selected compressed variants; this playground opens in demo mode.")
    render_playground()

with st.container():
    section(5, "Shrinking methods compared", "The Pareto chart compares the recorded model sizes and test perplexities for quantization, pruning, and mixed precision.")
    render_results()

with st.container():
    section(6, "Budget Advisor", "Choose a storage budget to see the same best-fitting variant recommendation as before.")
    render_budget_advisor()

with st.container():
    section(7, "What we proved / what we did not", "This study reports simulated compression behavior and calculated storage sizes, with some sizes checked against real packed files.")
    st.markdown("### What we measured vs what we did not")
    st.write("**Measured:** model quality metrics and reference CPU dynamic INT8 results are reported from the project data files. Packed-file sizes were checked against analytic size estimates.")
    st.write("**Analytic:** compression in the main PyTorch variants is simulated; sizes are calculated from the stored compression settings and verified against real packed files where available.")
    st.write("**Not measured:** no on-device latency or energy was measured for the simulated variants.")
    st.write("**Future work:** measure latency and energy on the intended phone or embedded hardware.")

with st.container():
    section(8, "Appendix", "Open a topic for token-level damage, supporting analysis tables, measurement records, definitions, or figures.")
    with st.expander("Damage heatmap", expanded=False):
        render_heatmap()
    with st.expander("Sensitivity charts", expanded=False):
        render_sensitivity()
    with st.expander("Claims table", expanded=False):
        render_claims_table()
    with st.expander("Gate statistics", expanded=False):
        render_gate_stats()
    with st.expander("Measurements table", expanded=False):
        render_measurements()
    with st.expander("Figures gallery", expanded=False):
        render_figures_gallery()
    with st.expander("Glossary", expanded=False):
        for metric_name, metric_description in METRIC_DEFINITIONS.items():
            st.markdown(f"**`{metric_name}`**: {metric_description}")
