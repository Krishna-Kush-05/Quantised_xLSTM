"""
src/loader.py - Model, tokenizer, and artifact loaders for Compression Lab.
Includes the proven xLSTM model loader logic with CPU float32 execution and st.cache_resource.
"""
import os
import json
import logging
from typing import Dict, Any, Tuple, Optional, List

# Streamlit caching decorators with graceful fallback for headless testing
try:
    import streamlit as st
    cache_resource = st.cache_resource
    cache_data = st.cache_data
except ImportError:
    def cache_resource(f):
        return f
    def cache_data(f):
        return f

try:
    import torch
except ImportError:
    torch = None

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

try:
    from src.model import XConfig, XLSTMLM
except Exception:
    try:
        from model import XConfig, XLSTMLM
    except Exception:
        XConfig = None
        XLSTMLM = None

logger = logging.getLogger(__name__)

# Standard ordered variant names from project specification
ORDERED_VARIANT_NAMES = [
    "fp16",
    "gptq_int8",
    "gptq_int4",
    "gptq_int3",
    "awq_int4",
    "mixed_updown",
    "sparsegpt_50",
    "wanda_50",
    "sparsegpt_75",
    "wanda_75",
]


def ensure_weights_available(assets_dir: str = "assets") -> None:
    """
    Verify that assets/variants/ and base_nonblock.pt exist.
    If missing, download from Hugging Face repo specified in WEIGHTS_REPO env var.
    """
    variants_dir = os.path.join(assets_dir, "variants")
    base_file = os.path.join(assets_dir, "base_nonblock.pt")

    has_base = os.path.isfile(base_file)
    has_variants = os.path.isdir(variants_dir) and len(os.listdir(variants_dir)) >= 10

    if not (has_base and has_variants):
        weights_repo = os.environ.get("WEIGHTS_REPO")
        if weights_repo:
            try:
                import huggingface_hub
                logger.info(f"Downloading weights snapshot from Hugging Face repo: {weights_repo}")
                huggingface_hub.snapshot_download(
                    repo_id=weights_repo,
                    local_dir=assets_dir,
                    allow_patterns=["variants/*", "base_nonblock.pt", "*.json", "*.csv", "*.jsonl"]
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to download model weights from Hugging Face repo '{weights_repo}': {e}"
                ) from e
        else:
            raise FileNotFoundError(
                f"Model weights are missing in '{assets_dir}' and env var WEIGHTS_REPO is not set. "
                "Please place base_nonblock.pt and variants/*.pt in assets/ or define WEIGHTS_REPO."
            )


@cache_resource
def get_model_config(assets_dir: str = "assets") -> Dict[str, Any]:
    """Load model_config.json containing XConfig parameters and sample prompts."""
    config_path = os.path.join(assets_dir, "model_config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)

# Alias for consistent naming
load_model_config = get_model_config


@cache_resource
def get_base_weights(assets_dir: str = "assets") -> Dict[str, Any]:
    """
    Load base non-block weights into CPU float32 memory.
    Cached across calls to avoid redundant disk I/O.
    """
    if torch is None:
        raise ImportError("PyTorch is required to load model weights.")
    ensure_weights_available(assets_dir)
    base_path = os.path.join(assets_dir, "base_nonblock.pt")
    return {k: v.float() for k, v in torch.load(base_path, map_location="cpu").items()}


@cache_resource
def load_variant(name: str, assets_dir: str = "assets") -> Any:
    """
    Proven loader logic:
    cfg = XConfig(**json.load(open("assets/model_config.json"))["cfg"])
    base = {k: v.float() for k, v in torch.load("assets/base_nonblock.pt", map_location="cpu").items()}
    def load_variant(name):
        m = XLSTMLM(cfg)
        sd = dict(base); sd.update({k: v.float() for k, v in torch.load(f"assets/variants/{name}.pt", map_location="cpu").items()})
        m.load_state_dict(sd); return m.eval()
    Runs on CPU in float32 under torch.no_grad(). Cached with st.cache_resource.
    """
    if torch is None:
        raise ImportError("PyTorch is required to load model weights.")

    cfg_data = get_model_config(assets_dir)["cfg"]
    cfg = XConfig(**cfg_data)
    base = get_base_weights(assets_dir)

    variant_file = os.path.join(assets_dir, "variants", f"{name}.pt")
    if not os.path.isfile(variant_file):
        ensure_weights_available(assets_dir)

    m = XLSTMLM(cfg)
    sd = dict(base)
    sd.update({k: v.float() for k, v in torch.load(variant_file, map_location="cpu").items()})
    m.load_state_dict(sd)
    return m.eval()


class FallbackTokenizer:
    """Simple whitespace/punctuation fallback tokenizer if tokenizers is not yet installed."""
    def __init__(self):
        self.vocab = {}
    def encode(self, text: str):
        class Output:
            ids = [min(abs(hash(w)) % 16384, 16383) for w in text.split()]
        return Output()
    def decode(self, ids: List[int]):
        return f"[Token sequence of length {len(ids)}]"



@cache_resource
def get_tokenizer(assets_dir: str = "assets"):
    """
    Load and compile Hugging Face tokenizer.
    Supports both Tokenizers 0.x and 1.x.
    """
    tok_file = os.path.join(assets_dir, "tokenizer.json")

    if not os.path.isfile(tok_file):
        raise FileNotFoundError(
            f"Tokenizer file not found: {tok_file}"
        )

    if Tokenizer is not None:
        tokenizer = Tokenizer.from_file(tok_file)

        # Tokenizers 1.x separates configuration
        # from the actual encoding/decoding object.
        if callable(getattr(tokenizer, "compile", None)):
            tokenizer = tokenizer.compile()

        logger.info(
            f"Tokenizer loaded successfully: {type(tokenizer).__name__}"
        )

        return tokenizer

    logger.warning(
        "HuggingFace tokenizers unavailable. Using FallbackTokenizer."
    )
    return FallbackTokenizer()




def encode_prompt_ids(tokenizer, text, max_tokens=200):
    """Encode text into token IDs, supporting Tokenizers v1.x."""

    active_tokenizer = tokenizer

    # Compile Tokenizers v1.x if encode() is unavailable
    if not callable(getattr(active_tokenizer, "encode", None)):
        if callable(getattr(active_tokenizer, "compile", None)):
            active_tokenizer = active_tokenizer.compile()
        else:
            raise TypeError(
                f"Unsupported tokenizer: {type(active_tokenizer)}"
            )

    enc = active_tokenizer.encode(text)

    if hasattr(enc, "ids"):
        token_ids = enc.ids
    elif hasattr(enc, "input_ids"):
        token_ids = enc.input_ids
    else:
        token_ids = enc

    return list(token_ids[:max_tokens])



# Data file readers
@cache_data
def load_variants_dict(assets_dir: str = "assets") -> Dict[str, Any]:
    """Load variants.json with calculated metrics, sizes, and speeds."""
    path = os.path.join(assets_dir, "variants.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@cache_data
def load_samples_json(assets_dir: str = "assets") -> Dict[str, Any]:
    """Load precomputed sample completions for instant Demo mode."""
    path = os.path.join(assets_dir, "samples.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@cache_data
def load_packed_check(assets_dir: str = "assets") -> Dict[str, Any]:
    """Load packed_check.json comparing real bit-packed files vs calculated sizes."""
    path = os.path.join(assets_dir, "packed_check.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@cache_data
def load_dynamic_int8_cpu(assets_dir: str = "assets") -> Dict[str, Any]:
    """Load dynamic_int8_cpu.json showing real PyTorch dynamic INT8 speedup reference."""
    path = os.path.join(assets_dir, "dynamic_int8_cpu.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@cache_data
def load_sens_jsonl(assets_dir: str = "assets") -> List[Dict[str, Any]]:
    """Load sens.jsonl layer and component sensitivity records."""
    path = os.path.join(assets_dir, "sens.jsonl")
    records = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records
