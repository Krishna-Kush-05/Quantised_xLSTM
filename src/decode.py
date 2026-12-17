"""Safe CPU decoding helpers for optional live xLSTM inference."""
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
import torch.nn.functional as F


def aggregate_topk(predictions: Mapping[str, Sequence[Tuple[str, float]]], limit: int = 5):
    """Align each model's top-k token probabilities into shared token rows."""
    token_scores: Dict[str, float] = {}
    probabilities: Dict[str, Dict[str, float]] = {}
    for model_name, entries in predictions.items():
        probabilities[model_name] = {}
        for token, probability in entries:
            token = str(token)
            probability = float(probability)
            probabilities[model_name][token] = probability
            token_scores[token] = max(token_scores.get(token, float("-inf")), probability)
    tokens = sorted(token_scores, key=token_scores.get, reverse=True)[:limit]
    aligned = {
        model_name: [probabilities[model_name].get(token, 0.0) for token in tokens]
        for model_name in predictions
    }
    return tokens, aligned


def apply_repetition_penalty(logits, input_ids, penalty: float = 1.15, window: int = 64):
    """Apply the standard sign-aware repetition penalty over recent token IDs."""
    if penalty <= 0:
        raise ValueError("penalty must be positive")
    adjusted = logits.clone()
    recent = input_ids[..., -window:] if window > 0 else input_ids[..., :0]
    if recent.numel() == 0:
        return adjusted
    indices = recent.to(device=adjusted.device, dtype=torch.long)
    selected = adjusted.gather(-1, indices)
    adjusted.scatter_(-1, indices, torch.where(selected < 0, selected * penalty, selected / penalty))
    return adjusted


def generate(model, idx, n_new: int, device="cpu", temperature: float = 0.5,
             top_k: int = 40, top_p: float = 0.9, repetition_penalty: float = 1.15,
             greedy: bool = False):
    """Generate up to 60 tokens with temperature, top-k/top-p and repetition control."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    temperature = min(float(temperature), 0.7)
    model.eval()
    idx = idx.to(device)
    with torch.no_grad():
        for _ in range(min(max(int(n_new), 0), 60)):
            context = idx[:, -model.cfg.ctx:]
            logits = model(context)[:, -1, :].float()
            logits = apply_repetition_penalty(logits, idx, repetition_penalty, 64)
            if greedy:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    kth = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1).values[..., -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cumulative = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                remove = cumulative - F.softmax(sorted_logits, dim=-1) >= top_p
                sorted_logits[remove] = float("-inf")
                logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_indices, sorted_logits)
                next_token = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat((idx, next_token), dim=1)
    return idx
