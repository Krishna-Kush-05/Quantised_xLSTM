"""Streamlit research page for the xLSTM compression experiments."""
import csv
import difflib
import html
import json
import os
import time
import unicodedata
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
RECORDED_PROMPTS = list(samples.get("fp16", {}).keys())
RUN_IDS = sorted({
    run_id
    for variant_records in samples.values()
    for prompt_records in variant_records.values()
    for run_id in prompt_records
})
RUN_OPTIONS = [f"Run {index + 1}" for index, _ in enumerate(RUN_IDS)]
RUN_ID_BY_LABEL = dict(zip(RUN_OPTIONS, RUN_IDS))


def local_checkpoints_available():
    """Return true only when all required local checkpoints exist."""
    return (
        (ASSETS / "base_nonblock.pt").is_file()
        and all((ASSETS / "variants" / f"{name}.pt").is_file() for name in ORDERED_VARIANT_NAMES)
    )


CHECKPOINTS_AVAILABLE = local_checkpoints_available() and torch is not None


def family_label(value):
    return {
        "baseline": "Original",
        "quantization": "Smaller numbers",
        "pruning": "Pruning",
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
    "sparsegpt_50": "Pruning - 50%",
    "wanda_50": "Pruning - 50% (alternate)",
    "sparsegpt_75": "Pruning - 75%",
    "wanda_75": "Pruning - 75% (alternate)",
}

METHOD_OPTIONS = {
    "Original": "fp16",
    "Smaller numbers - 8-bit": "gptq_int8",
    "Smaller numbers - 4-bit": "gptq_int4",
    "Smaller numbers - 3-bit": "gptq_int3",
    "Smart mix": "mixed_updown",
    "Pruning - 50%": "sparsegpt_50",
    "Pruning - 75%": "sparsegpt_75",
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


def sample_text(variant_name, prompt, run_id):
    record = samples.get(variant_name, {})
    if prompt in record:
        return record[prompt].get(run_id, "")
    return ""


def normalize_prompt(text):
    normalized = "".join(
        " " if unicodedata.category(character).startswith("P") else character.lower()
        for character in str(text)
    )
    return " ".join(normalized.split())


def match_prompt(text):
    """Return the closest recorded prompt and its punctuation-free similarity."""
    normalized_text = normalize_prompt(text)
    if not normalized_text:
        return None, 0.0

    best_prompt = None
    best_score = 0.0
    text_words = set(normalized_text.split())
    for prompt in RECORDED_PROMPTS:
        normalized_prompt = normalize_prompt(prompt)
        if not normalized_prompt:
            continue
        prompt_words = set(normalized_prompt.split())
        union = text_words | prompt_words
        overlap = len(text_words & prompt_words) / len(union) if union else 0.0
        score = max(
            difflib.SequenceMatcher(None, normalized_text, normalized_prompt, autojunk=False).ratio(),
            overlap,
        )
        if normalized_text.startswith(normalized_prompt) or normalized_prompt in normalized_text:
            score = 1.0
        if score > best_score:
            best_prompt, best_score = prompt, score
    return best_prompt, best_score


def _fill_custom_prompt(widget_key, prompt):
    st.session_state[f"{widget_key}_mode"] = "Write your own"
    st.session_state[f"{widget_key}_custom"] = prompt


def prompt_input(key):
    """Collect a preset or custom prompt and resolve it to a recorded prompt."""
    mode_key = f"{key}_mode"
    mode = st.radio(
        "Prompt",
        ["Choose a prompt", "Write your own"],
        key=mode_key,
        horizontal=True,
    )
    if mode == "Choose a prompt":
        if not RECORDED_PROMPTS:
            st.info("No recorded prompts are listed in the experiment data.")
            return "", None, 0.0, mode
        selected = st.selectbox(
            "Choose a prompt",
            RECORDED_PROMPTS,
            key=f"{key}_preset",
        )
        best_prompt, score = match_prompt(selected)
        st.caption(f"Closest recorded prompt: '{best_prompt}' (match {score:.0%})")
        return selected, best_prompt, score, mode

    text = st.text_input(
        "Write your own prompt",
        max_chars=200,
        key=f"{key}_custom",
    )
    best_prompt, score = match_prompt(text)
    if text.strip() and best_prompt is not None and score >= 0.25:
        st.caption(f"Closest recorded prompt: '{best_prompt}' (match {score:.0%})")
    elif text.strip():
        st.caption("No close recorded prompt. Try one of these:")
        prompt_columns = st.columns(4)
        for index, candidate in enumerate(RECORDED_PROMPTS):
            with prompt_columns[index % len(prompt_columns)]:
                st.button(
                    candidate,
                    key=f"{key}_suggestion_{index}",
                    type="secondary",
                    on_click=_fill_custom_prompt,
                    args=(key, candidate),
                )
    return text, best_prompt, score, mode


def status_steps(title, stages):
    """Run recorded-data operations while reporting what each step performs."""
    results = []
    with st.status(title, expanded=False) as progress:
        for label, operation in stages:
            progress.update(label=label, state="running")
            results.append(operation())
            time.sleep(0.4)
        progress.update(label="Complete", state="complete")
    return results


def word_comparison(reference, candidate):
    """Compute a word prefix, SequenceMatcher score, and marked candidate text."""
    reference_words = reference.split()
    candidate_words = candidate.split()
    matcher = difflib.SequenceMatcher(a=reference_words, b=candidate_words, autojunk=False)
    first_mismatch = next(
        (index for index, (left, right) in enumerate(zip(reference_words, candidate_words)) if left != right),
        min(len(reference_words), len(candidate_words)),
    )
    chunks = []
    removed = []
    changed_count = 0
    for operation, ref_start, ref_end, out_start, out_end in matcher.get_opcodes():
        output_words = candidate_words[out_start:out_end]
        if operation == "equal":
            chunks.extend(f'<span class="word-match">{html.escape(word)}</span>' for word in output_words)
        else:
            changed_count += max(ref_end - ref_start, out_end - out_start)
            chunks.extend(f'<span class="word-change">{html.escape(word)}</span>' for word in output_words)
            if operation in ("delete", "replace"):
                removed.extend(reference_words[ref_start:ref_end])
    total_words = max(len(reference_words), len(candidate_words))
    match_percent = matcher.ratio() * 100 if total_words else 100.0
    removed_markup = " ".join(
        f'<span class="word-change">{html.escape(word)}</span>' for word in removed
    )
    return {
        "prefix_words": first_mismatch,
        "match_percent": match_percent,
        "changed_words": changed_count,
        "total_words": total_words,
        "candidate_html": " ".join(chunks),
        "removed_html": removed_markup,
    }


def compare_outputs(method_names, prompt, run_id, output_map):
    reference = sample_text("fp16", prompt, run_id)
    comparisons = {
        name: word_comparison(reference, completion)
        for name, completion in output_map.items()
    }
    return {
        "prompt": prompt,
        "run_id": run_id,
        "reference": reference,
        "outputs": output_map,
        "comparisons": comparisons,
    }


def run_recorded_comparison(method_names, prompt, run_id):
    output_map = {name: sample_text(name, prompt, run_id) for name in method_names}
    return compare_outputs(method_names, prompt, run_id, output_map)


def highlight_difference(reference, candidate):
    ref_words = reference.split()
    candidate_words = candidate.split()
    return word_comparison(reference, candidate)["candidate_html"]


def render_scatter(selected_names=None):
    rows = [(name, values) for name, values in variants.items()]
    if go is None:
        st.table([
            {"Variant": display_variant(name), "Size (MB)": values["size_mb"],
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
            hovertemplate="%{text}<br>Size: %{x:.2f} MB<br>Confusion score: %{y:.2f}<extra></extra>",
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
            hovertemplate="You are here: %{text}<br>Size: %{x:.2f} MB<br>Confusion score: %{y:.2f}<extra></extra>",
        ))
    fig.update_layout(
        height=260,
        margin={"t": 18, "b": 48, "l": 52, "r": 15},
        xaxis_title="Size (MB)",
        yaxis_title="Confusion score (lower is better)",
        legend={"orientation": "h", "y": -0.3},
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_live_heatmap(text, variant_name, tokenizer):
    if not CHECKPOINTS_AVAILABLE:
        return
    fp16_model = load_variant("fp16", str(ASSETS))
    selected_model = load_variant(variant_name, str(ASSETS))
    if fp16_model is None or selected_model is None:
        raise RuntimeError("A local model checkpoint could not be loaded.")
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
        st.info("No component sensitivity records are listed.")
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
                st.info("No sensitivity records are listed for this comparison.")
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


def render_compare_results(result, method_names):
    columns = st.columns(len(method_names))
    for column, name in zip(columns, method_names):
        value = variants[name]
        completion = result["outputs"][name]
        comparison = result["comparisons"][name]
        removed = comparison["removed_html"]
        with column:
            st.markdown(
                f'<article class="method-card">'
                f'<div class="method-card-header"><span class="family-badge">{html.escape(family_label(value.get("family", "")))}</span>'
                f'<strong>{html.escape(display_variant(name))}</strong></div>'
                f'<div class="method-card-metrics">'
                f'<span><small>Size</small><b>{value["size_mb"]:.2f} MB</b></span>'
                f'<span><small>Confusion score</small><b>{value["ppl_test"]:.2f}</b></span>'
                f'<span><small>Same answer</small><b>{value["top1_agreement"]:.2f}%</b></span>'
                f'</div><div class="completion-text">{comparison["candidate_html"]}</div>'
                f'<p>Matches the original for the first {comparison["prefix_words"]} words.</p>'
                f'<p>Overall word-match: {comparison["match_percent"]:.1f}%</p>'
                f'{("<p>Removed from original: " + removed + "</p>") if removed else ""}'
                f'<small>Run {RUN_IDS.index(result["run_id"]) + 1}</small></article>',
                unsafe_allow_html=True,
            )


def render_damage_tiles(name):
    original = variants["fp16"]
    selected = variants[name]
    confusion_change = (selected["ppl_test"] / original["ppl_test"] - 1) * 100
    top5_change = selected["top5_acc"] - original["top5_acc"]
    size_saved = original["size_mb"] - selected["size_mb"]
    columns = st.columns(4)
    columns[0].metric(
        "Confusion score vs original",
        f"{confusion_change:+.2f}% {'worse' if confusion_change > 0 else 'better'}",
    )
    columns[1].metric("Same answer", f"{selected['top1_agreement']:.2f}%")
    columns[2].metric("Next-word top-5 accuracy change", f"{top5_change:+.2f} pp")
    columns[3].metric("Size saved", f"{size_saved:.2f} MB")


def render_damage_completion(result, name):
    comparison = result["comparisons"][name]
    changed = comparison["changed_words"]
    total = comparison["total_words"]
    st.markdown(
        f'<div class="completion-compare">'
        f'<div><strong>Original</strong><p class="completion-text">{html.escape(result["reference"])}</p></div>'
        f'<div><strong>{html.escape(display_variant(name))}</strong>'
        f'<p class="completion-text">{comparison["candidate_html"]}</p></div></div>',
        unsafe_allow_html=True,
    )
    st.write(f"{changed} of {total} words changed.")
    if comparison["removed_html"]:
        st.markdown(
            f'<p>Removed from original: {comparison["removed_html"]}</p>',
            unsafe_allow_html=True,
        )


def render_damage_layer_chart(selected_name):
    records = load_sens_jsonl(str(ASSETS))
    if selected_name == "gptq_int4":
        test_name = "GPTQ INT4"
        title = "Layer fragility — GPTQ INT4"
    elif selected_name == "sparsegpt_50":
        test_name = "SparseGPT 50%"
        title = "Layer fragility — SparseGPT 50%"
    else:
        test_name = "GPTQ INT4"
        title = "Layer fragility — recorded for 4-bit"
    layer_records = [
        record for record in records
        if record.get("kind") == "layer" and record.get("test") == test_name
    ]
    layer_records.sort(key=lambda record: int(record["target"]))
    st.markdown(f"#### {title}")
    if not layer_records:
        st.info("No matching layer records are listed in the sensitivity data.")
        return
    baseline = float(variants["fp16"]["ppl_test"])
    targets = [f"Block {record['target']}" for record in layer_records]
    deltas = [float(record["ppl_test"]) - baseline for record in layer_records]
    if go is None:
        st.table([
            {"Layer": target, "Added confusion score": delta}
            for target, delta in zip(targets, deltas)
        ])
        return
    fig = go.Figure(go.Bar(
        x=targets,
        y=deltas,
        marker_color=["#B91C1C" if delta > 0 else "#047857" for delta in deltas],
        hovertemplate="%{x}<br>Added confusion score: %{y:+.3f}<extra></extra>",
    ))
    fig.update_layout(
        height=240,
        margin={"t": 12, "b": 42, "l": 45, "r": 12},
        xaxis_title="Network block",
        yaxis_title="Added confusion score",
        template="plotly_white",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_compare_tab():
    st.write("Choose methods, a prompt, and a run to compare their recorded outputs.")
    default_methods = ["Original", "Smaller numbers - 4-bit", "Pruning - 75%"]
    selected_labels = st.multiselect(
        "Compare up to four methods",
        list(METHOD_OPTIONS),
        default=default_methods,
        max_selections=4,
        key="dial_methods",
    )
    method_names = [METHOD_OPTIONS[label] for label in selected_labels]
    prompt_text, matched_prompt, score, _ = prompt_input("compare_prompt")
    run_label = st.selectbox("Run 1 / Run 2", RUN_OPTIONS, key="compare_run")
    run_id = RUN_ID_BY_LABEL[run_label]
    clicked = st.button("Compare methods", type="primary", key="compare_methods")
    signature = (prompt_text, matched_prompt, tuple(method_names), run_label)

    if clicked:
        if matched_prompt is None or score < 0.25:
            st.session_state["compare_result"] = None
        elif not method_names:
            st.session_state["compare_result"] = None
            st.info("Choose at least one method to compare.")
        else:
            progress_values = {}
            progress_values["raw"] = prompt_text

            def find_run():
                progress_values["prompt"], progress_values["score"] = match_prompt(progress_values["raw"])
                return progress_values["prompt"]

            def load_outputs():
                progress_values["outputs"] = {
                    name: sample_text(name, progress_values["prompt"], run_id)
                    for name in method_names
                }
                return progress_values["outputs"]

            def compare_to_original():
                return compare_outputs(
                    method_names,
                    progress_values["prompt"],
                    run_id,
                    progress_values["outputs"],
                )

            results = status_steps("Comparing...", [
                ("Reading your prompt", lambda: progress_values["raw"].strip()),
                ("Finding the matching recorded run", find_run),
                ("Loading each method's output", load_outputs),
                ("Comparing with the original", compare_to_original),
            ])
            result = results[-1]
            result["signature"] = signature
            st.session_state["compare_result"] = result

    result = st.session_state.get("compare_result")
    if result and result.get("signature") == signature:
        render_compare_results(result, method_names)
        st.markdown("#### How these methods compare")
        render_scatter(method_names)
    st.caption("Results come from the recorded experiment run.")


def render_damage_tab():
    st.write("Choose a prompt, run, and method to compare its recorded result with the original.")
    prompt_text, matched_prompt, score, _ = prompt_input("damage_prompt")
    method_names = [name for name in ORDERED_VARIANT_NAMES if name != "fp16" and name in variants]
    damage_name = st.selectbox(
        "Method to analyze",
        method_names,
        format_func=display_variant,
        key="damage_method",
    )
    run_label = st.selectbox("Run 1 / Run 2", RUN_OPTIONS, key="damage_run")
    run_id = RUN_ID_BY_LABEL[run_label]
    clicked = st.button("Analyze damage", type="primary", key="analyze_damage")
    signature = (prompt_text, matched_prompt, damage_name, run_label)

    if clicked:
        if matched_prompt is None or score < 0.25:
            st.session_state["damage_result"] = None
        else:
            progress_values = {"raw": prompt_text}

            def find_run():
                progress_values["prompt"], progress_values["score"] = match_prompt(progress_values["raw"])
                return progress_values["prompt"]

            def load_output():
                progress_values["outputs"] = {
                    damage_name: sample_text(damage_name, progress_values["prompt"], run_id)
                }
                return progress_values["outputs"]

            def compare_to_original():
                return compare_outputs(
                    [damage_name],
                    progress_values["prompt"],
                    run_id,
                    progress_values["outputs"],
                )

            results = status_steps("Comparing...", [
                ("Reading your prompt", lambda: progress_values["raw"].strip()),
                ("Finding the matching recorded run", find_run),
                ("Loading the selected method's output", load_output),
                ("Comparing with the original", compare_to_original),
            ])
            result = results[-1]
            result["signature"] = signature
            st.session_state["damage_result"] = result

    result = st.session_state.get("damage_result")
    if result and result.get("signature") == signature:
        render_damage_tiles(damage_name)
        render_damage_completion(result, damage_name)
        if CHECKPOINTS_AVAILABLE:
            try:
                _, tokenizer = safe_prompt_ids(prompt_text)
                if tokenizer is not None:
                    render_live_heatmap(prompt_text, damage_name, tokenizer)
            except Exception:
                st.info("A token-by-token comparison could not be computed on this run.")
        render_damage_layer_chart(damage_name)
        st.markdown("#### Layer sensitivity")
        render_sensitivity_block()
        st.markdown("#### Gate statistics")
        render_gate_table()
    st.caption("Results come from the recorded experiment run.")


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
                f'<span>Size: {best["size_mb"]:.2f} MB</span>'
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
                    f'<span>Size: {second["size_mb"]:.2f} MB</span>'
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
    st.caption("Results come from the recorded experiment run. Recommendations use size and confusion score, not device speed.")


def claim_text(raw):
    translations = {
        "Quantization beats pruning (8-bit vs 50% sparsity)": "Smaller numbers keep the score lower than removing half the parameters.",
        "Quantization beats pruning (4-bit vs 75% sparsity)": "Smaller numbers keep the score lower than removing three quarters of the parameters.",
        "AWQ is the best quantizer (4-bit)": "AWQ is the best 4-bit method.",
        "SparseGPT beats Wanda (50% sparsity)": "One pruning method scores better than the other at the 50% setting.",
        "SparseGPT beats Wanda (75% sparsity)": "One pruning method scores better than the other at the 75% setting.",
        "Unstructured beats 2:4 (SparseGPT)": "Individual parameter removal beats the structured pattern in this result.",
        "Unstructured beats 2:4 (Wanda)": "Individual parameter removal beats the structured pattern in this result.",
        "Compressed 25M beats a small12 trained from scratch (similar size)": "A compressed larger model beats a similarly sized smaller model trained from scratch.",
        "Compressed 25M beats a small6 trained from scratch (similar size)": "A compressed larger model beats a smaller model trained from scratch.",
        "Mixed precision (our fix) beats uniform INT4": "The smart mix scores better than a uniform 4-bit setting.",
        "Most fragile xLSTM layer type (GPTQ INT4)": "The records identify which layer type is most sensitive to shrinking.",
        "Pruning hurts out-of-domain text more than in-domain (relative to quantization)": "Removing parameters causes a larger penalty outside the training domain.",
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
                    status, cls = "Not recorded", "not-recorded"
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
            "Size (MB)": value.get("size_mb"),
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
        f'<span>Size: {fp32_size:.2f} MB to {int8_size:.2f} MB ({savings:.1f}% reduction)</span>'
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
    st.caption("Results come from the recorded experiment run.")


with tabs[1]:
    render_compare_tab()


with tabs[2]:
    render_damage_tab()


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
    st.caption("Results come from the recorded experiment run.")
