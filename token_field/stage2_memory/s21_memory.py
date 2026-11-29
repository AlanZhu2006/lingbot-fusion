"""Place retrieval, deterministic KV merging, and the causal closed-form value write."""
from contextlib import contextmanager
import math
import numpy as np
import torch
import torch.nn.functional as F

from . import stream

BUDGETS = (72, 18)
WIDTH = 64
BLOCK = 16
WINDOW = 64
ANCHORS = 8


def eligible(t):
    """Number of wholly evicted, contiguous 16-frame submaps at model frame t."""
    return max(0, (t - WINDOW + 1 - ANCHORS) // BLOCK)


def centres(x, count):
    blocks = np.asarray(x, dtype=np.float64)[ANCHORS:ANCHORS + BLOCK * count].reshape(count, BLOCK, 3)
    finite = np.isfinite(blocks).all(-1)
    out = np.full((count, 3), np.nan)
    for i in range(count):
        if finite[i].any():
            out[i] = blocks[i, finite[i]].mean(0)
    return out


def retrieval(poses, oracle=False):
    xyz = np.asarray(poses)[:, :3, 3]
    keys = centres(xyz, eligible(len(xyz) - 1))
    ids = np.full(len(xyz), -1, dtype=np.int32)
    for t in range(WINDOW + ANCHORS, len(xyz)):
        available = keys[:eligible(t)]
        query = xyz[t if oracle else t-1]
        good = np.flatnonzero(np.isfinite(available).all(-1))
        if len(good) and np.isfinite(query).all():
            ids[t] = good[np.sum((available[good]-query)**2, axis=-1).argmin()]
    return ids, keys


@contextmanager
def accurate(device):
    a, b = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.autocast(device.type, enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = a
        torch.backends.cudnn.allow_tf32 = b


def cluster(k, v, m):
    """Per-head unit-mass Lloyd updates. First minimum wins ties; zero-mass slots stay inactive."""
    h, n, d = k.shape
    if m == n:
        return k.clone(), v.clone(), torch.zeros((h, n), device=k.device), 0
    x, y = k.float(), v.float()
    c = x[:, torch.arange(m, device=x.device) * n // m].contiguous()
    previous = None
    steps = 0
    while True:
        labels = (c.square().sum(-1)[:, None] - 2 * (x @ c.transpose(1, 2))).argmin(-1)
        if previous is not None and torch.equal(labels, previous):
            break
        # Dense indicators give deterministic sums without unordered scatter-add atomics.
        weights = (torch.arange(m, device=x.device)[None,:,None] == labels[:,None,:]).float()
        count = weights.sum(-1)
        avg = weights / count.clamp_min(1)[...,None]
        c = torch.where(count[...,None] > 0, avg @ x, c)
        previous = labels
        steps += 1
    return c.to(k.dtype), (avg @ y).to(v.dtype), count.log(), steps


def residual_rows(all_output, all_lse, page_output, page_lse, q, ck, cv, bias):
    """Replace one source page in the historical native read, holding the live complement fixed.

    Dividing all partition functions by Z_all avoids subtracting two nearly identical output
    vectors. Each output row of X is w*phi. Y is exactly O_star-O0 in the same normalization.
    """
    logits = q.float() @ ck.float().transpose(-1, -2) / math.sqrt(q.shape[-1]) + bias[:,None,:]
    lm = logits.logsumexp(-1)
    p = (page_lse - all_lse).exp()
    c = (lm - all_lse).exp()
    den = (1 - p).clamp_min(0) + c
    phi = logits.softmax(-1)
    design = (c / den)[...,None] * phi
    target = ((p[...,None] * (page_output-all_output) +
               c[...,None] * (all_output-phi @ cv.float())) / den[...,None])
    return design, target


def solve_design(x, y):
    """X is FP32. Use its default pinv rank, with FP64 cross products and a small spectral solve."""
    xd = x.double()
    g = xd.transpose(-1, -2) @ xd
    rhs = xd.transpose(-1, -2) @ y.double()
    return solve_products(g, rhs, x.shape[-2])


def solve_products(g, rhs, rows):
    # Eigenvalues of X^T X are squared singular values. Accumulation in FP64 keeps the
    # FP32 rank boundary resolvable for these 36,603-row designs.
    lam, u = np.linalg.eigh(g.cpu().numpy())
    m = g.shape[-1]
    threshold = (max(rows, m) * np.finfo(np.float32).eps)**2 * lam[:, -1:]
    keep = lam > threshold
    inv = np.divide(1., lam, where=keep, out=np.zeros_like(lam))
    coef = u @ (inv[...,None] * (u.transpose(0,2,1) @ rhs.cpu().numpy()))
    return torch.as_tensor(coef, device=g.device, dtype=torch.float32), keep.sum(-1)


def corrected(v, delta):
    return (v.float() + delta).to(v.dtype)


def fp32_read(q, k, v):
    """Exact uncompressed FP32 softmax and FP32 LSE, bounded temporary memory."""
    if q.is_cuda:
        try:
            out, lse, *_ = torch.ops.aten._scaled_dot_product_efficient_attention(
                q.float(), k.float(), v.float(), None, True)
            return out, lse[..., :q.shape[-2]]
        except (RuntimeError, NotImplementedError) as e:
            if not any(s in str(e).lower() for s in ("kernel", "support", "implement")):
                raise
    os, zs = [], []
    for part in q.split(32 if k.shape[-2] > 4096 else 1024, dim=-2):
        o, z = stream.partial(part.float(), k, v)
        os.append(o)
        zs.append(z)
    return torch.cat(os, dim=-2), torch.cat(zs, dim=-1)


def reader(q, live, memory):
    k, v, bias = memory
    if bias is None:
        old = stream.partial(q, k, v)
    else:
        old = stream.partial(q, k, v, bias)
    return stream.merge(live, old)[0].to(q.dtype)
