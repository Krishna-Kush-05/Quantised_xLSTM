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
    palette = ["#0072B2", "#D55E00"]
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


def sample_text(variant_name, prompt):
    record = samples.get(variant_name, {})
    if prompt in record:
        return record[prompt].get("0", "")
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


def render_scatter(selected_name):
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
    selected = variants[selected_name]
    fig.add_trace(go.Scatter(
        x=[selected["size_mb"]], y=[selected["ppl_test"]], mode="markers+text",
        name="You are here", text=["You are here"], textposition="top center",
        marker={"size": 17, "color": "#F0B429", "line": {"color": "#20283A", "width": 2}},
        hovertemplate="You are here<br>Stored size: %{x:.2f} MB<br>Confusion score: %{y:.2f}<extra></extra>",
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
        st.markdown(
            f'<div class="advisor-verdict"><strong>Best fit: {html.escape(display_variant(best["name"]))}</strong> '
            f'· {best["size_mb"]:.2f} MB · confusion score {best["ppl_test"]:.2f} · '
            f'{best["top1_agreement"]:.1f}% same answer as the original '
            f'· {savings:.1f}% smaller than the original.</div>',
            unsafe_allow_html=True,
        )
        if second:
            st.caption(
                f"Next best recorded option: {display_variant(second['name'])}, "
                f"{second['size_mb']:.2f} MB, confusion score {second['ppl_test']:.2f}."
            )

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


def render_gate_table():
    gate_path = ASSETS / "gate_stats.csv"
    records = read_csv(gate_path)
    for record in records:
        if "" in record:
            record["Layer"] = record.pop("")
        if "Unnamed: 0" in record:
            record["Layer"] = record.pop("Unnamed: 0")
    if pd is not None:
        st.dataframe(pd.DataFrame(records), use_container_width=True, height=260, hide_index=True)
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
    st.write("Choose a shrinking method and prompt to inspect recorded results, compare live next words when weights are available, and view stored completions.")
    method_label = st.selectbox("Choose a compression method", list(METHOD_OPTIONS), key="dial_method")
    selected_name = METHOD_OPTIONS[method_label]
    selected = variants[selected_name]
    st.caption(f"Recorded method: {selected.get('label', selected_name)}")
    prompt_options = list(samples.get("fp16", {}).keys()) or PROMPTS
    prompt_mode = st.radio("Prompt", ["Choose a sample", "Write your own"], horizontal=True, key="prompt_mode")
    if prompt_mode == "Choose a sample":
        prompt = st.selectbox("Choose a prompt", prompt_options, key="sample_prompt")
    else:
        prompt = st.text_area("Enter a prompt (up to 200 tokens)", value=prompt_options[0] if prompt_options else "", height=70, key="custom_prompt")
    prompt_ids, tokenizer = safe_prompt_ids(prompt)
    if len(prompt_ids) >= 200:
        st.caption("The prompt is limited to 200 tokens.")

    gauge_cols = st.columns(3)
    size_change = (selected["size_mb"] / original["size_mb"] - 1) * 100
    gauge_cols[0].metric("Stored size", f"{selected['size_mb']:.2f} MB", f"{size_change:+.1f}% vs original", delta_color="inverse")
    gauge_cols[1].metric("Same answer as the original", f"{selected['top1_agreement']:.2f}%")
    gauge_cols[2].metric("Confusion score - lower is better", f"{selected['ppl_test']:.2f}")

    compare_button = st.button(
        "Compare next words",
        type="primary",
        disabled=(not WEIGHTS_AVAILABLE or selected_name == "fp16"),
        key="compare_next_words",
    )
    if WEIGHTS_AVAILABLE:
        if selected_name == "fp16":
            st.caption("Choose a smaller variant to compare it with the original.")
        if compare_button:
            try:
                if not prompt_ids or tokenizer is None:
                    raise RuntimeError("The prompt could not be encoded by the local tokenizer.")
                original_predictions = decode_topk(load_variant("fp16", str(ASSETS)), prompt_ids, tokenizer)
                selected_predictions = decode_topk(load_variant(selected_name, str(ASSETS)), prompt_ids, tokenizer)
                prediction_models = {"Original": original_predictions, "Selected": selected_predictions}
                render_prediction_chart(prediction_models)
                verdict = "Same top word" if original_predictions[0][0] == selected_predictions[0][0] else "Different top word"
                st.markdown(f"<div class='prediction-verdict'>{verdict}</div>", unsafe_allow_html=True)
            except Exception:
                st.info("Live next-word inference could not load here. The recorded size and agreement values above remain available.")
    else:
        st.info("Live next-word predictions need local model weights. Recorded size, agreement, and confusion score are shown; no prompt-specific probabilities are available.")

    st.markdown("#### How this method compares")
    render_scatter(selected_name)
    with st.expander("See full text samples (small model, so simple text is expected)", expanded=False):
        st.caption("A small model writes simple text. The research question is whether shrinking changes its output.")
        reference_text = sample_text("fp16", prompt)
        selected_text = sample_text(selected_name, prompt)
        if not reference_text or not selected_text:
            st.info("Stored completions are available for the eight sample prompts; this custom prompt has no stored completion.")
        else:
            original_col, selected_col = st.columns(2)
            with original_col:
                st.markdown("**Original**")
                st.write(reference_text)
            with selected_col:
                st.markdown(f"**{method_label}**")
                st.markdown(highlight_difference(reference_text, selected_text), unsafe_allow_html=True)


with tabs[2]:
    st.write("Enter a passage to compare token-level changes when local model weights are available, then inspect which recorded components are most sensitive.")
    heatmap_default = sample_text("fp16", PROMPTS[0]) if PROMPTS else ""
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
        st.info("Token-level damage is unavailable: this checkout has no local checkpoints or recorded token-by-token results.")
    elif analyze_damage:
        try:
            prompt_ids, heatmap_tokenizer = safe_prompt_ids(heatmap_text)
            if not prompt_ids or heatmap_tokenizer is None:
                raise RuntimeError("The passage could not be tokenized.")
            render_live_heatmap(heatmap_text, damage_name, heatmap_tokenizer)
        except Exception:
            st.info("The token-level comparison could not be loaded on this machine.")
    st.markdown("#### Component sensitivity")
    render_sensitivity_block()


with tabs[3]:
    st.write("Set a device storage budget to find the recorded variant with the lowest confusion score that fits.")
    render_budget_advisor()


with tabs[4]:
    st.write("Review which results were measured from real files, calculated from model settings, and left for future device tests.")
    evidence_cols = st.columns(3)
    packed_records = load_packed_check(str(ASSETS))
    int8_record = load_dynamic_int8_cpu(str(ASSETS))
    evidence_cards = [
        ("Measured", "Real packed files were reloaded and their recorded scores closely matched in-memory scores. The CPU 8-bit run is a separate reference."),
        ("Calculated", f"Variant sizes and device fit are calculated. The existing state-memory estimate is {2.08:.2f} MB."),
        ("Not measured yet", "Phone and board speed, energy use, and battery impact still need direct device tests."),
    ]
    for column, (heading, copy) in zip(evidence_cols, evidence_cards):
        with column:
            st.markdown(f'<div class="evidence-card"><strong>{heading}</strong><p>{copy}</p></div>', unsafe_allow_html=True)
    st.caption(f"Packed-file comparisons recorded for {len(packed_records)} variants. CPU reference speedup values: prompt {int8_record.get('prefill_speedup', 0):.2f}×, generation {int8_record.get('gen_speedup', 0):.2f}×.")

    st.markdown("#### Claim checks")
    render_claims()
    with st.expander("Gate statistics", expanded=False):
        render_gate_table()
    with st.expander("Full recorded metrics", expanded=False):
        render_metrics_table()
    with st.expander("Packed-file checks", expanded=False):
        render_packed_evidence()
    with st.expander("Paper figures", expanded=False):
        render_paper_figure()
