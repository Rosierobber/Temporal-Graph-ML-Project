"""Vectorised EdgeBank / R-EdgeBank evaluation for very large TGB datasets (numpy only).

Same semantics as scripts/redgebank.py: memory is updated after every batch of 200 queries,
the window is rho * (train time span) and ends at the latest time seen before the batch.
Memory is never materialised as a dict: the last-seen time of a pair at a batch is found
by a binary search in an array sorted by (pair, edge index).
Modes: 'inf' (EdgeBank-inf), 'tw' (EdgeBank-tw), 'pure' (parameter-free R-EdgeBank:
score = last-seen time, unseen pair = 0)."""
import time
import numpy as np

SHIFT = 27                      # supports up to 2**27 = 134M edges
MASK = (1 << SHIFT) - 1

def build_pair_index(S, D, n_nodes):
    n = len(S)
    assert n < (1 << SHIFT), "too many edges for the index"
    key = S.astype(np.int64) * n_nodes + D.astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    del key
    comp = (inv.reshape(-1).astype(np.int64) << SHIFT) + np.arange(n, dtype=np.int64)
    del inv
    comp.sort()
    return uk, comp

def last_seen_time(uk, comp, T, qkeys, b0):
    """time of the latest edge with pair key qkeys and global edge index < b0 (NaN if none)."""
    pos = np.searchsorted(uk, qkeys)
    pos = np.minimum(pos, len(uk) - 1)
    found = uk[pos] == qkeys
    q = (pos.astype(np.int64) << SHIFT) + b0
    p = np.searchsorted(comp, q, side="left") - 1
    ok = found & (p >= 0)
    cv = comp[np.maximum(p, 0)]
    ok &= (cv >> SHIFT) == pos
    return np.where(ok, T[cv & MASK], np.nan)

def midrank_rr(sc, valid):
    """TGB's MRR: rank = 0.5 * (#neg > pos + #neg >= pos) + 1. Also returns #negatives tied with the positive."""
    pos, neg, v = sc[:, :1], sc[:, 1:], valid[:, 1:]
    gt = ((neg > pos) & v).sum(1)
    ge = ((neg >= pos) & v).sum(1)
    return 1.0 / (0.5 * (gt + ge) + 1.0), (ge - gt)

def evaluate_fast(S, D, T, tr, va, te, split, neg_fn, modes=("inf", "tw", "pure"), rho=0.15,
                  batch=200, max_q=None, chunk=50000, index=None, n_nodes=None, verbose=True):
    S, D, T = np.asarray(S), np.asarray(D), np.asarray(T, dtype=np.float64)
    n_nodes = n_nodes or int(max(S.max(), D.max())) + 1
    assert np.all(np.diff(T) >= 0), "edges must be sorted by time"
    t_build = time.time()
    uk, comp = index if index is not None else build_pair_index(S, D, n_nodes)
    idx = te if split == "test" else va
    if max_q: idx = idx[:max_q]
    assert idx[-1] - idx[0] + 1 == len(idx), "split is not contiguous"
    g_first = int(idx[0])
    t_tr = T[tr]; W = rho * float(t_tr.max() - t_tr.min()); t0 = float(t_tr.min())
    out = {m: dict(rr=[], ties=[], true_sc=[]) for m in modes}; seen_all = []
    tq = time.time()
    for c0 in range(0, len(idx), chunk):
        sel = idx[c0:c0 + chunk]; m = len(sel)
        sb, db, tb = S[sel], D[sel], T[sel]
        negs = neg_fn(sb, db, tb)
        L = max(len(x) for x in negs)
        cand = np.full((m, 1 + L), -1, dtype=np.int64); cand[:, 0] = db
        for j, x in enumerate(negs): cand[j, 1:1 + len(x)] = x
        valid = cand >= 0
        b0 = g_first + (np.arange(c0, c0 + m) // batch) * batch       # first edge index of each query's batch
        keys = np.where(valid, sb[:, None].astype(np.int64) * n_nodes + cand, -1)
        lam = last_seen_time(uk, comp, T, keys.ravel(), np.repeat(b0, 1 + L)).reshape(m, 1 + L)
        seen = ~np.isnan(lam)
        lo = (T[b0 - 1] - W)[:, None]                                   # window start for each query
        with np.errstate(invalid="ignore"):
            inwin = seen & (lam >= lo)
        for mode in modes:
            if mode == "inf": sc = seen.astype(np.float64)
            elif mode == "tw": sc = inwin.astype(np.float64)
            elif mode == "pure": sc = np.where(seen, 1.0 + lam - t0, 0.0)
            else: raise ValueError(mode)
            rr, ties = midrank_rr(sc, valid)
            out[mode]["rr"].append(rr.astype(np.float32)); out[mode]["ties"].append(ties.astype(np.int32))
            out[mode]["true_sc"].append(sc[:, 0].astype(np.float32))
        seen_all.append(seen[:, 0])
        if verbose and (c0 // chunk) % 10 == 0:
            print(f"  {c0 + m:>10,}/{len(idx):,} queries | {time.time() - tq:.0f}s", flush=True)
    res = {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in out.items()}
    res["seen"] = np.concatenate(seen_all)
    res["secs"] = time.time() - tq; res["index_secs"] = tq - t_build
    return res
