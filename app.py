"""Streamlit guided demo for the xLSTM compression experiments."""
import csv
import difflib
import html
import json
import os
from pathlib import Path

import streamlit as st

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

try:
    import torch
except ImportError:
    torch = None

from src.decode import aggregate_topk
from src.loader import (
    ORDERED_VARIANT_NAMES,
    encode_prompt_ids,
    get_tokenizer,
    load_dynamic_int8_cpu,
    load_packed_check,
    load_samples_json,
    load_sens_jsonl,
    load_variant,
    load_variants_dict,
)
from src.metrics import generate_heatmap_tokens, recommend_variant


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
EMBEDDING_FLOOR_MB = 12.67

st.set_page_config(
    page_title="Compression Lab: xLSTM Language Model",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

with (ROOT / "assets_ui" / "style.css").open("r", encoding="utf-8-sig") as style_file:
    st.markdown(f"<style>{style_file.read()}</style>", unsafe_allow_html=True)


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as source:
        return json.load(source)


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


variants = load_variants_dict(str(ASSETS))
samples = load_samples_json(str(ASSETS))
model_config = read_json(ASSETS / "model_config.json")
PROMPTS = list(model_config.get("prompts", []))
STORED_SEEDS = sorted({
    seed
    for variant_records in samples.values()
    for prompt_records in variant_records.values()
    for seed in prompt_records
})


def local_weights_available():
    """Return true only when all local checkpoints required by the demo exist."""
    return (
        (ASSETS / "base_nonblock.pt").is_file()
        and all((ASSETS / "variants" / f"{name}.pt").is_file() for name in ORDERED_VARIANT_NAMES)
    )


WEIGHTS_AVAILABLE = local_weights_available() and torch is not None


def family_label(value):
    return {
        "baseline": "Original",
        "quantization": "Smaller numbers",
        "pruning": "Deleted weights",
        "mixed": "Smart mix",
        "joint": "Combined methods",
    }.get(str(value).lower(), "Recorded variant")


VARIANT_NAMES = {
    "fp16": "Original",
    "gptq_int8": "Smaller numbers - 8-bit",
    "gptq_int4": "Smaller numbers - 4-bit",
    "gptq_int3": "Smaller numbers - 3-bit",
    "awq_int4": "Smaller numbers - 4-bit (alternate)",
    "mixed_updown": "Smart mix",
    "sparsegpt_50": "Deleted weights - 50%",
    "wanda_50": "Deleted weights - 50% (alternate)",
    "sparsegpt_75": "Deleted weights - 75%",
    "wanda_75": "Deleted weights - 75% (alternate)",
}

METHOD_OPTIONS = {
    "Original": "fp16",
    "Smaller numbers - 8-bit": "gptq_int8",
    "Smaller numbers - 4-bit": "gptq_int4",
    "Smaller numbers - 3-bit": "gptq_int3",
    "Smart mix": "mixed_updown",
    "Deleted weights - 50%": "sparsegpt_50",
    "Deleted weights - 75%": "sparsegpt_75",
}


def display_variant(name):
    return VARIANT_NAMES.get(name, variants.get(name, {}).get("label", name))


def set_budget(value):
    st.session_state["budget_slider"] = value


def safe_prompt_ids(text):
    try:
        tokenizer = get_tokenizer(str(ASSETS))
        return encode_prompt_ids(tokenizer, text, max_tokens=200), tokenizer
    except Exception:
        return [], None


def decode_topk(model, input_ids, tokenizer):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor([input_ids], dtype=torch.long))[:, -1, :].float()
        probabilities = torch.softmax(logits, dim=-1)[0]
        values, indices = torch.topk(probabilities, k=min(5, probabilities.numel()))
    results = []
    for token_id, probability in zip(indices.tolist(), values.tolist()):
        token = tokenizer.decode([int(token_id)]).replace("Ġ", " ").strip()
        results.append((token or f"token {int(token_id)}", float(probability)))
    return results


def render_prediction_chart(predictions):
    tokens, aligned = aggregate_topk(predictions, limit=10)
    if go is None:
        st.table([
            {"Next word": token, **{name: aligned[name][index] for name in aligned}}
            for index, token in enumerate(tokens)
        ])
        return
    fig = go.Figure()
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
    for color, (name, probabilities) in zip(palette, aligned.items()):
        fig.add_trace(go.Bar(
            name=name,
            y=tokens,
            x=probabilities,
            orientation="h",
            marker_color=color,
            hovertemplate="%{y}<br>Probability: %{x:.3f}<extra>%{fullData.name}</extra>",
        ))
    fig.update_layout(
        barmode="group",
        height=270,
        margin={"t": 20, "b": 45, "l": 10, "r": 20},
        xaxis={"title": "Probability", "tickformat": ".0%", "rangemode": "tozero"},
        yaxis={"title": "Next word", "autorange": "reversed"},
        legend={"orientation": "h", "y": 1.12},
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)


def sample_text(variant_name, prompt, seed):
    record = samples.get(variant_name, {})
    if prompt in record:
        return record[prompt].get(seed, "")
    return ""


def highlight_difference(reference, candidate):
    ref_words = reference.split()
    candidate_words = candidate.split()
    matcher = difflib.SequenceMatcher(a=ref_words, b=candidate_words, autojunk=False)
    chunks = []
    for operation, _, _, start, finish in matcher.get_opcodes():
        words = candidate_words[start:finish]
        if operation in ("replace", "insert"):
            chunks.extend(f"<mark>{html.escape(word)}</mark>" for word in words)
        else:
            chunks.extend(html.escape(word) for word in words)
    return " ".join(chunks)


def render_scatter(selected_names=None):
    rows = [(name, values) for name, values in variants.items()]
    if go is None:
        st.table([
            {"Variant": display_variant(name), "Stored size (MB)": values["size_mb"],
             "Confusion score": values["ppl_test"]}
            for name, values in rows
        ])
        return
    colors = {
        "baseline": "#565B66",
        "quantization": "#0072B2",
        "pruning": "#D55E00",
        "mixed": "#009E73",
        "joint": "#CC79A7",
    }
    fig = go.Figure()
    for family in sorted({record.get("family", "") for _, record in rows}):
        points = [(name, record) for name, record in rows if record.get("family", "") == family]
        fig.add_trace(go.Scatter(
            x=[record["size_mb"] for _, record in points],
            y=[record["ppl_test"] for _, record in points],
            mode="markers",
            name=family_label(family),
            marker={"size": 10, "color": colors.get(family, "#687386"), "opacity": 0.72},
            text=[record.get("label", display_variant(name)) for name, record in points],
            customdata=[name for name, _ in points],
            hovertemplate="%{text}<br>Stored size: %{x:.2f} MB<br>Confusion score: %{y:.2f}<extra></extra>",
        ))
    selected_names = [name for name in (selected_names or []) if name in variants]
    if selected_names:
        selected_points = [variants[name] for name in selected_names]
        fig.add_trace(go.Scatter(
            x=[record["size_mb"] for record in selected_points],
            y=[record["ppl_test"] for record in selected_points],
            mode="markers+text",
            name="You are here",
            text=[display_variant(name) for name in selected_names],
            textposition="top center",
            marker={"size": 16, "color": "#F0B429", "line": {"color": "#20283A", "width": 2}},
            hovertemplate="You are here: %{text}<br>Stored size: %{x:.2f} MB<br>Confusion score: %{y:.2f}<extra></extra>",
        ))
    fig.update_layout(
        height=260,
        margin={"t": 18, "b": 48, "l": 52, "r": 15},
        xaxis_title="Stored size (MB)",
        yaxis_title="Confusion score (lower is better)",
        legend={"orientation": "h", "y": -0.3},
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_live_heatmap(text, variant_name, tokenizer):
    fp16_model = load_variant("fp16", str(ASSETS))
    selected_model = load_variant(variant_name, str(ASSETS))
    result = generate_heatmap_tokens(
        tokenizer=tokenizer,
        text=text,
        fp16_model=fp16_model,
        var_model=selected_model,
        variant_name=variant_name,
        variant_meta=variants[variant_name],
        fp16_meta=variants["fp16"],
    )

    encoded = tokenizer.encode(text)
    offsets = getattr(encoded, "offsets", [])
    entries = result.get("tokens", [])
    if not offsets or len(offsets) < len(entries):
        st.info("The tokenizer did not provide word positions, so this passage cannot be highlighted reliably.")
        return

    parts = []
    cursor = 0
    for index, entry in enumerate(entries):
        start, end = offsets[index]
        if end <= start or start < cursor:
            continue
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))
        fragment = html.escape(text[start:end])
        delta = float(entry.get("delta", 0.0))
        opacity = min(abs(delta) / 2.0, 0.75)
        if delta > 0:
            background = f"rgba(190, 45, 55, {opacity:.3f})"
        elif delta < 0:
            background = f"rgba(20, 132, 91, {opacity:.3f})"
        else:
            background = "transparent"
        tooltip = (
            f"Original token score: {entry.get('nll_fp16', 0.0):.3f}; "
            f"selected token score: {entry.get('nll_var', 0.0):.3f}; "
            f"difference: {delta:+.3f}"
        )
        parts.append(
            f'<span title="{html.escape(tooltip, quote=True)}" '
            f'style="background:{background};border-radius:3px">{fragment}</span>'
        )
        cursor = end
    parts.append(html.escape(text[cursor:]))
    st.markdown(
        '<div class="heatmap-text">' + "".join(parts) + "</div>",
        unsafe_allow_html=True,
    )
    score_cols = st.columns(3)
    score_cols[0].metric("Original confusion score", f"{result['ppl_fp16']:.2f}")
    score_cols[1].metric("Selected confusion score", f"{result['ppl_var']:.2f}")
    score_cols[2].metric("Average token change", f"{result['mean_delta']:+.3f}")
    st.caption("Red marks a higher token loss; green marks a lower token loss. Hover for the recorded token scores.")


def render_sensitivity_block():
    records = load_sens_jsonl(str(ASSETS))
    selected = {
        record.get("target"): record
        for record in records
        if record.get("kind") == "component" and record.get("test") == "GPTQ INT4"
    }
    order = ["q", "k", "v", "igate", "fgate", "up", "down"]
    if not selected:
        st.info("Recorded component sensitivity is unavailable.")
        return
    baseline = float(variants["fp16"]["ppl_test"])
    items = []
    for target in order:
        record = selected.get(target)
        if record is None:
            continue
        delta = float(record["ppl_test"]) - baseline
        color = "fragile" if target in ("up", "down") else "robust"
        tooltip = f"Added confusion score: {delta:+.3f} in the recorded single-component test"
        items.append(
            f'<div class="layer-block {color}" title="{html.escape(tooltip, quote=True)}">'
            f'<strong>{html.escape(target)}</strong><small>{family_label("quantization")}</small></div>'
        )
    st.markdown('<div class="block-diagram">' + "".join(items) + "</div>", unsafe_allow_html=True)
    st.caption("Only two layers are fragile, so we protect only those.")


def render_sensitivity_charts():
    records = [
        record for record in load_sens_jsonl(str(ASSETS))
        if record.get("test") in ("GPTQ INT4", "SparseGPT 50%")
        and record.get("kind") in ("component", "layer")
    ]
    baseline = float(variants["fp16"]["ppl_test"])
    component_records = [record for record in records if record.get("kind") == "component"]
    block_records = [record for record in records if record.get("kind") == "layer"]

    chart_columns = st.columns(2)

    def chart(container, records_for_chart, key, axis_title, is_block=False):
        if not records_for_chart:
            with container:
                st.info("The recorded sensitivity results are unavailable.")
            return
        if go is None:
            rows = [
                {key: record.get("target"), "Method": record.get("test"),
                 "Added confusion score": float(record["ppl_test"]) - baseline}
                for record in records_for_chart
            ]
            with container:
                st.table(rows)
            return
        fig = go.Figure()
        for method, color in (("GPTQ INT4", "#0072B2"), ("SparseGPT 50%", "#D55E00")):
            method_records = [record for record in records_for_chart if record.get("test") == method]
            if not method_records:
                continue
            targets = [record.get("target") for record in method_records]
            if is_block:
                targets = [f"Block {target}" for target in targets]
            deltas = [float(record["ppl_test"]) - baseline for record in method_records]
            fig.add_trace(go.Bar(
                name=method,
                x=targets,
                y=deltas,
                marker_color=color,
                hovertemplate="%{x}<br>Added confusion score: %{y:+.3f}<extra>%{fullData.name}</extra>",
            ))
        fig.update_layout(
            barmode="group", height=260, margin={"t": 18, "b": 45, "l": 40, "r": 12},
            xaxis_title=axis_title, yaxis_title="Added confusion score",
            template="plotly_white", legend={"orientation": "h", "y": 1.12},
        )
        with container:
            st.plotly_chart(fig, use_container_width=True)

    chart(chart_columns[0], component_records, "target", "Component")
    chart(chart_columns[1], block_records, "target", "Network block", is_block=True)


def render_budget_advisor():
    st.session_state.setdefault("budget_slider", 25.0)
    preset_columns = st.columns(4)
    presets = [("Phone", 1000.0), ("Raspberry Pi", 500.0), ("ESP32", 8.0), ("Microcontroller", 1.0)]
    for column, (label, amount) in zip(preset_columns, presets):
        with column:
            st.button(label, key=f"budget_preset_{int(amount)}", on_click=set_budget, args=(amount,), type="secondary")

    budget = st.slider(
        "Device storage budget (MB)", min_value=1.0, max_value=1000.0,
        step=0.1, key="budget_slider",
    )
    best, second, eligible = recommend_variant(budget, variants)
    if best is None:
        smallest = min(variants.values(), key=lambda value: value["size_mb"])
        if budget < EMBEDDING_FLOOR_MB:
            st.markdown(
                '<div class="budget-no-fit"><strong>No variant fits.</strong> The embedding table alone is '
                f'{EMBEDDING_FLOOR_MB:.2f} MB, which is above this budget. '
                f'The smallest recorded variant is {html.escape(display_variant(smallest["name"]))} '
                f'at {smallest["size_mb"]:.2f} MB.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info(f"No recorded variant fits this {budget:.1f} MB budget.")
    else:
        savings = (1.0 - best["size_mb"] / variants["fp16"]["size_mb"]) * 100
        card_columns = st.columns(2)
        with card_columns[0]:
            st.markdown(
                f'<div class="advisor-card top-pick"><small>Top Pick</small>'
                f'<strong>{html.escape(display_variant(best["name"]))}</strong>'
                f'<span>Stored size: {best["size_mb"]:.2f} MB</span>'
                f'<span>Confusion score: {best["ppl_test"]:.2f}</span>'
                f'<span>Same answer as original: {best["top1_agreement"]:.1f}%</span>'
                f'<span>Size reduction: {savings:.1f}%</span></div>',
                unsafe_allow_html=True,
            )
        with card_columns[1]:
            if second:
                second_savings = (1.0 - second["size_mb"] / variants["fp16"]["size_mb"]) * 100
                st.markdown(
                    f'<div class="advisor-card next-best"><small>Next-Best</small>'
                    f'<strong>{html.escape(display_variant(second["name"]))}</strong>'
                    f'<span>Stored size: {second["size_mb"]:.2f} MB</span>'
                    f'<span>Confusion score: {second["ppl_test"]:.2f}</span>'
                    f'<span>Same answer as original: {second["top1_agreement"]:.1f}%</span>'
                    f'<span>Size reduction: {second_savings:.1f}%</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("No second recorded option fits this budget.")

    rows = []
    eligible_names = {value["name"] for value in eligible}
    for name in ORDERED_VARIANT_NAMES:
        if name not in variants:
            continue
        value = variants[name]
        if best and name == best["name"]:
            status = "Recommended"
        elif name in eligible_names:
            status = "Fits"
        else:
            status = "Over budget"
        rows.append({
            "Status": status,
            "Method": display_variant(name),
            "Family": family_label(value.get("family", "")),
            "Size (MB)": f"{value['size_mb']:.2f}",
            "Confusion score": f"{value['ppl_test']:.2f}",
            "Same answer as original": f"{value['top1_agreement']:.1f}%",
        })
    if pd is not None:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, height=290, hide_index=True)
    else:
        st.table(rows)
    st.caption("The recommendation uses the recorded size and confusion score. It does not test device loading or speed.")


def claim_text(raw):
    translations = {
        "Quantization beats pruning (8-bit vs 50% sparsity)": "Smaller numbers keep the score lower than removing half the weights.",
        "Quantization beats pruning (4-bit vs 75% sparsity)": "Smaller numbers keep the score lower than removing three quarters of the weights.",
        "AWQ is the best quantizer (4-bit)": "AWQ is the best 4-bit method.",
        "SparseGPT beats Wanda (50% sparsity)": "One weight-removal method scores better than the other at the 50% setting.",
        "SparseGPT beats Wanda (75% sparsity)": "One weight-removal method scores better than the other at the 75% setting.",
        "Unstructured beats 2:4 (SparseGPT)": "Individual weight removal beats the structured pattern in this result.",
        "Unstructured beats 2:4 (Wanda)": "Individual weight removal beats the structured pattern in this result.",
        "Compressed 25M beats a small12 trained from scratch (similar size)": "A compressed larger model beats a similarly sized smaller model trained from scratch.",
        "Compressed 25M beats a small6 trained from scratch (similar size)": "A compressed larger model beats a smaller model trained from scratch.",
        "Mixed precision (our fix) beats uniform INT4": "The smart mix scores better than a uniform 4-bit setting.",
        "Most fragile xLSTM layer type (GPTQ INT4)": "The records identify which layer type is most sensitive to shrinking.",
        "Pruning hurts out-of-domain text more than in-domain (relative to quantization)": "Removing weights causes a larger penalty outside the training domain.",
    }
    return translations.get(raw, "A recorded research claim is checked against the experiment results.")


def render_claims():
    claims = read_csv(ASSETS / "claims_check.csv")
    split_at = (len(claims) + 1) // 2
    columns = st.columns(2)
    for column, subset in zip(columns, (claims[:split_at], claims[split_at:])):
        with column:
            for row in subset:
                raw_status = str(row.get("our_xlstm_result", "")).upper()
                if raw_status == "SUPPORTED":
                    status, cls = "Supported", "supported"
                elif raw_status == "NOT SUPPORTED":
                    status, cls = "Not supported", "not-supported"
                else:
                    status, cls = "Unavailable", "unavailable"
                st.markdown(
                    f'<div class="claim-row"><span>{html.escape(claim_text(row.get("claim", "")))}</span>'
                    f'<strong class="claim-badge {cls}">{status}</strong></div>',
                    unsafe_allow_html=True,
                )


def render_metrics_table():
    rows = []
    for name in ORDERED_VARIANT_NAMES:
        value = variants.get(name)
        if value is None:
            continue
        gpu = value.get("gpu", {})
        rows.append({
            "Method": display_variant(name),
            "Family": family_label(value.get("family", "")),
            "Stored size (MB)": value.get("size_mb"),
            "Test confusion score": value.get("ppl_test"),
            "Outside-domain confusion score": value.get("ppl_ood"),
            "Same answer as original (%)": value.get("top1_agreement"),
            "Next-word accuracy (%)": value.get("top1_acc"),
            "Top-five accuracy (%)": value.get("top5_acc"),
            "Judge fluency score": value.get("judged_ppl"),
            "Bigram variety": value.get("distinct2"),
            "GPU prompt time (ms)": gpu.get("prefill_ms"),
            "GPU generation rate (tokens/s)": gpu.get("gen_tok_s"),
        })
    if pd is not None:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, height=300, hide_index=True)
    else:
        st.table(rows)
    st.caption("The GPU timings come from simulated compression variants running as ordinary PyTorch tensors.")


def render_packed_evidence():
    packed = load_packed_check(str(ASSETS))
    if packed:
        rows = []
        for name, record in packed.items():
            rows.append({
                "Method": display_variant(name),
                "Packed size (MB)": record.get("packed_file_mb"),
                "Calculated size (MB)": record.get("analytic_mb"),
                "In-memory score": record.get("ppl_in_memory"),
                "Reloaded score": record.get("ppl_from_packed_file"),
            })
        if pd is not None:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.table(rows)
    else:
        st.info("No packed-file verification records are available.")


def render_cpu_reference():
    result = load_dynamic_int8_cpu(str(ASSETS))
    fp32_size = float(result.get("size_fp32_mb", 0.0))
    int8_size = float(result.get("size_int8_mb", 0.0))
    savings = (1.0 - int8_size / fp32_size) * 100 if fp32_size else 0.0
    st.markdown(
        f'<div class="cpu-reference-card"><strong>Separate CPU 8-bit reference</strong>'
        f'<span>Stored size: {fp32_size:.2f} MB to {int8_size:.2f} MB ({savings:.1f}% reduction)</span>'
        f'<span>Prompt speedup: {float(result.get("prefill_speedup", 1.0)):.2f}×</span>'
        f'<span>Generation speedup: {float(result.get("gen_speedup", 1.0)):.2f}×</span>'
        f'<small>This reference is not one of the simulated variants.</small></div>',
        unsafe_allow_html=True,
    )


def render_gate_table():
    gate_path = ASSETS / "gate_stats.csv"
    records = read_csv(gate_path)
    for record in records:
        if "" in record:
            record["Layer"] = record.pop("")
        if "Unnamed: 0" in record:
            record["Layer"] = record.pop("Unnamed: 0")
    if pd is not None:
        frame = pd.DataFrame(records)
        columns = ["Layer"] + [column for column in frame.columns if column != "Layer"]
        st.dataframe(frame[columns], use_container_width=True, height=230, hide_index=True)
    else:
        st.table(records)


def render_paper_figure():
    figures_dir = ASSETS / "figures"
    figures = sorted(figures_dir.glob("*.png")) if figures_dir.is_dir() else []
    if not figures:
        st.info("No paper figures are available in this checkout.")
        return
    labels = [f"Figure {index + 1}" for index in range(len(figures))]
    selected_label = st.selectbox("Choose a figure", labels, key="paper_figure_select")
    index = labels.index(selected_label)
    st.image(str(figures[index]), caption=selected_label)


st.title("Compression Lab: xLSTM Language Model")
tabs = st.tabs(["Overview", "Shrink it yourself", "See the damage", "Will it fit my device?", "Evidence"])


with tabs[0]:
    st.write(f"Phones and small boards have limited memory; we shrank a small language model {len(variants) - 1} ways and measured the changes.")
    overview_left, overview_right = st.columns([0.9, 1.1])
    original = variants["fp16"]
    smart_mix = variants["mixed_updown"]
    smallest_variant = min(variants.values(), key=lambda value: value["size_mb"])
    size_reduction = (1 - smart_mix["size_mb"] / original["size_mb"]) * 100
    quality_change = (smart_mix["ppl_test"] / original["ppl_test"] - 1) * 100
    with overview_left:
        st.markdown("### Why this experiment matters")
        st.write("Models that are too large cannot fit in limited device memory. We compared the original with nine smaller variants and recorded how their measured language-model results changed.")
    with overview_right:
        st.markdown(f"""
        <div class="overview-stats">
          <div class="overview-stat"><small>Smart mix size reduction</small><div class="stat-value">{size_reduction:.1f}%</div></div>
          <div class="overview-stat"><small>Confusion score change</small><div class="stat-value">{quality_change:+.2f}%</div></div>
          <div class="overview-stat"><small>Smallest recorded size</small><div class="stat-value">{smallest_variant['size_mb']:.2f} MB</div></div>
        </div>
        """, unsafe_allow_html=True)
    flow_count = len(variants) - 1
    st.markdown(f"""
    <div class="guided-flow">
      <div><b>Train</b><small>Start with a small language model.</small></div><i>→</i>
      <div><b>Shrink {flow_count} ways</b><small>Try different size-saving methods.</small></div><i>→</i>
      <div><b>Measure damage</b><small>Check quality and same-answer rates.</small></div><i>→</i>
      <div><b>Pick a fit</b><small>Compare variants with a device budget.</small></div>
    </div>
    <div class="honesty-strip">Sizes are calculated and checked against real packed files; speed on real devices is future work.</div>
    """, unsafe_allow_html=True)


with tabs[1]:
    st.write("Choose up to four methods and one stored prompt to compare their recorded results and completions.")
    method_labels = list(METHOD_OPTIONS)
    default_methods = ["Original", "Smaller numbers - 4-bit", "Deleted weights - 75%"]
    selected_labels = st.multiselect(
        "Compare up to 4 methods",
        method_labels,
        default=default_methods,
        max_selections=4,
        key="dial_methods",
    )
    selected_names = [METHOD_OPTIONS[label] for label in selected_labels]
    prompt_options = list(samples.get("fp16", {}).keys()) or PROMPTS
    prompt_modes = ["Choose a sample", "Write your own"] if WEIGHTS_AVAILABLE else ["Choose a sample"]
    prompt_mode = st.radio("Prompt", prompt_modes, horizontal=True, key="prompt_mode")
    if prompt_mode == "Choose a sample":
        prompt = st.selectbox("Choose a prompt", prompt_options, key="sample_prompt")
    else:
        prompt = st.text_area("Write your own prompt (up to 200 tokens)", height=70, key="custom_prompt")
    seed = st.selectbox(
        "Stored sample",
        STORED_SEEDS,
        format_func=lambda value: f"Stored sample {STORED_SEEDS.index(value) + 1}",
        key="stored_seed",
    )
    prompt_ids, tokenizer = safe_prompt_ids(prompt)
    if len(prompt_ids) >= 200:
        st.caption("The prompt is limited to 200 tokens.")
    if not WEIGHTS_AVAILABLE:
        st.caption("Write your own prompts and live next-word comparison need model weights.")

    reference_text = sample_text("fp16", prompt, seed)
    if selected_names:
        method_columns = st.columns(len(selected_names))
        for column, name in zip(method_columns, selected_names):
            value = variants[name]
            completion = sample_text(name, prompt, seed)
            displayed_completion = (
                highlight_difference(reference_text, completion) if name != "fp16" and reference_text
                else html.escape(completion)
            )
            if not completion:
                displayed_completion = "No stored completion for this sample."
            with column:
                st.markdown(
                    f'<article class="method-card">'
                    f'<div class="method-card-header"><span class="family-badge">{html.escape(family_label(value.get("family", "")))}</span>'
                    f'<strong>{html.escape(display_variant(name))}</strong></div>'
                    f'<small class="technical-caption">{html.escape(value.get("label", name))}</small>'
                    f'<div class="method-card-metrics">'
                    f'<span><small>Size</small><b>{value["size_mb"]:.2f} MB</b></span>'
                    f'<span><small>Confusion score</small><b>{value["ppl_test"]:.2f}</b></span>'
                    f'<span><small>Same answer</small><b>{value["top1_agreement"]:.2f}%</b></span>'
                    f'</div><div class="completion-text">{displayed_completion}</div></article>',
                    unsafe_allow_html=True,
                )
    else:
        st.info("Choose at least one method to compare.")

    compare_button = st.button(
        "Compare next words",
        type="primary",
        disabled=(not WEIGHTS_AVAILABLE or not selected_names or selected_names == ["fp16"]),
        key="compare_next_words",
    )
    if WEIGHTS_AVAILABLE:
        if compare_button:
            try:
                if not prompt_ids or tokenizer is None:
                    raise RuntimeError("The prompt could not be encoded by the local tokenizer.")
                model_names = list(dict.fromkeys(["fp16", *selected_names]))
                predictions = {
                    display_variant(name): decode_topk(load_variant(name, str(ASSETS)), prompt_ids, tokenizer)
                    for name in model_names
                }
                render_prediction_chart(predictions)
                original_top = predictions[display_variant("fp16")][0][0]
                verdicts = [
                    "Same top word" if predictions[display_variant(name)][0][0] == original_top else "Different top word"
                    for name in selected_names if name != "fp16"
                ]
                if verdicts:
                    st.markdown(f"<div class='prediction-verdict'>{html.escape(' / '.join(verdicts))}</div>", unsafe_allow_html=True)
            except Exception:
                st.info("Live next-word inference could not load here. The recorded size and agreement values above remain available.")
    else:
        pass

    st.markdown("#### How the selected methods compare")
    render_scatter(selected_names)
    with st.expander("See full text samples (small model, so simple text is expected)", expanded=False):
        st.caption("A small model writes simple text. The first words that differ from Original are highlighted.")
        st.caption(f"Stored sample {STORED_SEEDS.index(seed) + 1} is selected.")


with tabs[2]:
    st.write("Inspect recorded component and block sensitivity, and compare token-level highlighting when local weights are available.")
    heatmap_default = sample_text("fp16", PROMPTS[0], "0") if PROMPTS else ""
    if not heatmap_default:
        heatmap_default = PROMPTS[0] if PROMPTS else ""
    heatmap_text = st.text_area("Passage to inspect", value=heatmap_default, height=90, key="damage_passage")
    damage_options = [name for name in ORDERED_VARIANT_NAMES if name != "fp16" and name in variants]
    damage_name = st.selectbox(
        "Choose a method to compare",
        damage_options,
        format_func=display_variant,
        key="damage_method",
    )
    analyze_damage = st.button("Analyze this passage", type="primary", disabled=not WEIGHTS_AVAILABLE, key="analyze_damage")
    if not WEIGHTS_AVAILABLE:
        st.info("Token-level highlighting needs model weights; no saved token-by-token results are available.")
    elif analyze_damage:
        try:
            prompt_ids, heatmap_tokenizer = safe_prompt_ids(heatmap_text)
            if not prompt_ids or heatmap_tokenizer is None:
                raise RuntimeError("The passage could not be tokenized.")
            render_live_heatmap(heatmap_text, damage_name, heatmap_tokenizer)
        except Exception:
            st.info("The token-level comparison could not be loaded on this machine.")
    st.markdown("#### Recorded sensitivity")
    render_sensitivity_charts()
    st.markdown("#### Layer sensitivity")
    render_sensitivity_block()
    st.markdown("#### Gate statistics")
    render_gate_table()


with tabs[3]:
    st.write("Set a device storage budget to find the recorded variant with the lowest confusion score that fits.")
    render_budget_advisor()


with tabs[4]:
    st.write("Review which results were measured from real files, calculated from model settings, and left for future device tests.")
    evidence_cols = st.columns(3)
    evidence_cards = [
        ("Measured", "Selected packed files were reloaded and their scores closely matched in-memory results. The CPU 8-bit run is a separate reference."),
        ("Calculated", f"Variant sizes and device fit are calculated. The existing state-memory estimate is {2.08:.2f} MB."),
        ("Not measured yet", "Phone and board speed, energy use, and battery impact still need direct device tests."),
    ]
    for column, (heading, copy) in zip(evidence_cols, evidence_cards):
        with column:
            st.markdown(f'<div class="evidence-card"><strong>{heading}</strong><p>{copy}</p></div>', unsafe_allow_html=True)

    with st.expander("Size and confusion comparison", expanded=False):
        render_scatter()
    with st.expander("Full recorded metrics", expanded=False):
        render_metrics_table()
    with st.expander("Packed-file check", expanded=False):
        render_packed_evidence()
    with st.expander("CPU 8-bit reference", expanded=False):
        render_cpu_reference()
    with st.expander("Claim checks", expanded=False):
        render_claims()
    with st.expander("Paper figures", expanded=False):
        render_paper_figure()
