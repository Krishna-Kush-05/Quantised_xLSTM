"""xlc_core.py - model, data and evaluation helpers for the xLSTM compression project."""
import os, math, json, time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, asdict

ROOT = os.environ.get('XLC_ROOT', '/content/drive/MyDrive/xlstm_compress')
DATA, RUNS = f'{ROOT}/data', f'{ROOT}/runs'
RES = f"{ROOT}/{os.environ.get('XLC_RESDIR', 'results')}"
FIG = f"{ROOT}/{os.environ.get('XLC_FIGDIR', 'figures')}"


def make_dirs():
    for p in [ROOT, DATA, RUNS, RES, FIG]:
        os.makedirs(p, exist_ok=True)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ------------------------------------------------------------------ model
@dataclass
class XConfig:
    vocab_size: int = 16384
    d_model: int = 384
    n_layers: int = 7
    n_heads: int = 4
    proj_factor: int = 2
    conv_k: int = 4
    ctx: int = 256


# main25 = the model we compress. small12 / small6 = smaller models trained from scratch
# whose size equals the 8-bit / 4-bit compressed main model (used in notebook 8).
PRESETS = {
    'main25': dict(d_model=384, n_layers=7, n_heads=4, proj_factor=2),
    'small12': dict(d_model=256, n_layers=7, n_heads=4, proj_factor=2),
    'small6': dict(d_model=192, n_layers=5, n_heads=4, proj_factor=2),
}


class CausalConv1d(nn.Module):
    def __init__(self, dim, k):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, k, groups=dim, padding=k - 1)

    def forward(self, x):  # x: (B, S, D)
        y = self.conv(x.transpose(1, 2))[..., :x.size(1)]
        return y.transpose(1, 2)


class MHNorm(nn.Module):
    """Per-head LayerNorm (no bias) used on the mLSTM cell output."""
    def __init__(self, nh, dim, eps=1e-5):
        super().__init__()
        self.nh, self.eps = nh, eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        B, S, I = x.shape
        xh = x.float().view(B, S, self.nh, I // self.nh)
        xh = F.layer_norm(xh, (I // self.nh,), eps=self.eps).view(B, S, I)
        return (xh * self.weight).to(x.dtype)


def mlstm_parallel(q, k, v, ig, fg, nh, eps=1e-6):
    """Parallel (training-friendly) form of the mLSTM cell, from the xLSTM paper.
    q,k,v: (B,S,I); ig,fg: (B,S,NH) gate pre-activations. Gate maths is done in float32."""
    B, S, I = q.shape
    dh = I // nh
    q = (q * dh ** -0.5).view(B, S, nh, dh).transpose(1, 2)
    k = k.view(B, S, nh, dh).transpose(1, 2)
    v = v.view(B, S, nh, dh).transpose(1, 2)
    ig = ig.transpose(1, 2).float()                      # (B,NH,S)
    lf = F.logsigmoid(fg.transpose(1, 2).float())        # log forget gate
    cs = torch.cumsum(lf, dim=-1)
    dt = cs.unsqueeze(-1) - cs.unsqueeze(-2) + ig.unsqueeze(-2)   # (B,NH,S,S)
    mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=q.device))
    dt = dt.masked_fill(~mask, float('-inf'))
    m = dt.max(dim=-1, keepdim=True).values              # stabiliser state
    d = torch.exp(dt - m)
    s = (q @ k.transpose(-1, -2)).float() * d
    n = torch.maximum(s.sum(-1, keepdim=True).abs(), torch.exp(-m).clamp(max=1e6))
    s = s / (n + eps)
    h = s.to(v.dtype) @ v
    return h.transpose(1, 2).reshape(B, S, I)


class MLSTMBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        inner = cfg.proj_factor * d
        self.nh = cfg.n_heads
        self.norm = nn.LayerNorm(d)
        self.up = nn.Linear(d, 2 * inner, bias=False)
        self.conv = CausalConv1d(inner, cfg.conv_k)
        self.q = nn.Linear(inner, inner, bias=False)
        self.k = nn.Linear(inner, inner, bias=False)
        self.v = nn.Linear(inner, inner, bias=False)
        self.igate = nn.Linear(3 * inner, cfg.n_heads)
        self.fgate = nn.Linear(3 * inner, cfg.n_heads)
        self.outnorm = MHNorm(cfg.n_heads, inner)
        self.skip = nn.Parameter(torch.ones(inner))
        self.down = nn.Linear(inner, d, bias=False)

    def forward(self, x):
        h = self.norm(x)
        u, z = self.up(h).chunk(2, dim=-1)
        c = F.silu(self.conv(u))
        q, k, v = self.q(c), self.k(c), self.v(u)
        g = torch.cat([q, k, v], dim=-1)
        cell = mlstm_parallel(q, k, v, self.igate(g), self.fgate(g), self.nh)
        cell = self.outnorm(cell) + self.skip * c
        return x + self.down(cell * F.silu(z))


class XLSTMLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([MLSTMBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = nn.LayerNorm(cfg.d_model)
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.down.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
            nn.init.zeros_(b.igate.weight); nn.init.normal_(b.igate.bias, std=0.1)
            nn.init.zeros_(b.fgate.weight)
            with torch.no_grad():
                b.fgate.bias.copy_(torch.linspace(3.0, 6.0, cfg.n_heads))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def hidden(self, idx):
        """Returns (list of every block's output, final normed hidden state)."""
        x = self.emb(idx)
        outs = []
        for b in self.blocks:
            x = b(x)
            outs.append(x)
        return outs, self.norm_f(x)

    def forward(self, idx, targets=None):
        _, h = self.hidden(idx)
        logits = F.linear(h, self.emb.weight)            # tied output layer
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))


def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    emb = model.emb.weight.numel()
    lin = sum(m.weight.numel() for b in model.blocks for m in
              [b.up, b.q, b.k, b.v, b.igate, b.fgate, b.down])
    return dict(total=tot, embedding=emb, block_linear=lin, other=tot - emb - lin)


# ------------------------------------------------------------------ data
def open_bin(name):
    return np.memmap(f'{DATA}/{name}.bin', dtype=np.uint16, mode='r')


def get_batch(data, B, S, device, gen):
    ix = gen.integers(0, len(data) - S - 1, size=B)
    x = np.stack([data[i:i + S] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + S] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def get_calib(data, n, ctx, seed):
    """n random windows of ctx tokens -> LongTensor (n, ctx). Different seed = different calibration set."""
    gen = np.random.default_rng(seed)
    ix = gen.integers(0, len(data) - ctx - 1, size=n)
    return torch.from_numpy(np.stack([data[i:i + ctx] for i in ix]).astype(np.int64))


@torch.no_grad()
def eval_ppl(model, data, ctx, bs=32, max_windows=None, device=None, amp=False):
    """Perplexity over non-overlapping windows of ctx tokens (fp32 unless amp=True)."""
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    n = (len(data) - 1) // ctx
    if max_windows:
        n = min(n, max_windows)
    arr = np.asarray(data[:n * ctx + 1]).astype(np.int64)
    X = torch.from_numpy(arr[:-1]).view(n, ctx)
    Y = torch.from_numpy(arr[1:]).view(n, ctx)
    tot, cnt = 0.0, 0
    for i in range(0, n, bs):
        x, y = X[i:i + bs].to(device), Y[i:i + bs].to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=(amp and device.type == 'cuda')):
            logits = model(x)
        tot += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1), reduction='sum').item()
        cnt += y.numel()
    model.train(was_training)
    return math.exp(tot / cnt)


@torch.no_grad()
def generate(model, idx, n_new, device, temperature=0.8, top_k=40):
    model.eval()
    idx = idx.to(device)
    for _ in range(n_new):
        logits = model(idx[:, -model.cfg.ctx:])[:, -1, :].float() / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float('inf')
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


# ------------------------------------------------------------------ run I/O
def save_atomic(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_run(run, device, name='final.pt'):
    ck = torch.load(f'{RUNS}/{run}/{name}', map_location='cpu', weights_only=False)
    cfg = XConfig(**ck['cfg'])
    model = XLSTMLM(cfg)
    model.load_state_dict(ck['model'])
    return model.to(device).eval(), cfg, ck.get('info', {})


def _clean(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def append_jsonl(name, row):
    os.makedirs(RES, exist_ok=True)
    with open(f'{RES}/{name}.jsonl', 'a') as f:
        f.write(json.dumps(_clean(row)) + '\n')


def load_jsonl(name):
    p = f'{RES}/{name}.jsonl'
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]
