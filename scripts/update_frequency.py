"""Does the timing of memory updates change the MRR of the memory methods?

Same scores, negatives and midrank MRR as redgebank_fast.py; only the moment at which scored
edges enter the memory changes:
  edge       after every single edge
  timestamp  memory holds only edges with time strictly before the query time
  batchK     after every K test edges (batch200 = the setting used in the paper)
Methods: inf, tw (EdgeBank, window 0.15), recency0.15 (recency inside that window),
lr (Local Recency: score = last time the pair was seen, unseen pairs last).
lr_optimistic / lr_pessimistic use the best / worst rank among ties (diagnostic only).

python scripts/update_frequency.py --selftest
python scripts/update_frequency.py --data tgbl-wiki
"""
import argparse, csv, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from redgebank_fast import build_pair_index, SHIFT, MASK

UPDATES = ["edge", "timestamp", "batch50", "batch200", "batch1000"]
METHODS = ["inf", "tw", "recency0.15", "lr"]
RHO = 0.15
# batch200 values already reported in the paper: inf, tw, lr, recurring share
PAPER = {"tgbl-wiki":    (0.4947, 0.5710, 0.7248, 0.8382),
         "tgbl-review":  (0.0229, 0.0253, 0.0284, 0.0106),
         "tgbl-coin":    (0.3590, 0.5796, 0.7795, 0.8764),
         "tgbl-comment": (0.1285, 0.1494, 0.2219, 0.1747),
         "tgbl-flight":  (0.1670, 0.3871, 0.8745, 0.9760)}


def memory_end(update, T, first, i):
    """Memory for query edge i holds exactly the edges with index < memory_end."""
    if update == "edge": return i.copy()
    if update == "timestamp": return np.searchsorted(T, T[i], side="left")
    k = int(update[len("batch"):])
    return first + ((i - first) // k) * k


def ranks(score, valid):
    pos, neg, v = score[:, :1], score[:, 1:], valid[:, 1:]
    return ((neg > pos) & v).sum(1), ((neg >= pos) & v).sum(1)   # optimistic, pessimistic (0-based)


def evaluate(S, D, T, train, test, neg_fn, updates=UPDATES, chunk=20000, verbose=True):
    S, D, T = np.asarray(S), np.asarray(D), np.asarray(T, dtype=np.float64)
    assert np.all(np.diff(T) >= 0), "edges must be sorted by time"
    assert test[-1] - test[0] + 1 == len(test), "test split is not contiguous"
    n_nodes = int(max(S.max(), D.max())) + 1
    uk, comp = build_pair_index(S, D, n_nodes)
    first, t0 = int(test[0]), float(T[0])
    W = RHO * float(T[train].max() - T[train].min())
    keep = METHODS + ["lr_optimistic", "lr_pessimistic", "seen", "same_time", "same_time_pair"]
    out = {u: {k: [] for k in keep} for u in updates}
    start = time.time()
    for c0 in range(0, len(test), chunk):
        i = test[c0:c0 + chunk]; m = len(i)
        negs = neg_fn(S[i], D[i], T[i])
        L = max(len(x) for x in negs)
        cand = np.full((m, 1 + L), -1, dtype=np.int64); cand[:, 0] = D[i]
        for j, x in enumerate(negs): cand[j, 1:1 + len(x)] = x
        valid = cand >= 0
        keys = np.where(valid, S[i][:, None].astype(np.int64) * n_nodes + cand, -1)
        pid = np.minimum(np.searchsorted(uk, keys), len(uk) - 1)     # pair id of every candidate
        known = uk[pid] == keys
        for u in updates:
            end = memory_end(u, T, first, i)
            p = np.searchsorted(comp, (pid.astype(np.int64) << SHIFT) + end[:, None], side="left") - 1
            cv = comp[np.maximum(p, 0)]
            seen = known & (p >= 0) & ((cv >> SHIFT) == pid)
            last = np.where(seen, T[cv & MASK], t0)                  # last time the pair was seen
            inwin = seen & (last >= (T[end - 1] - W)[:, None])
            recency = 1.0 + last - t0                                # always >= 1; unseen pairs get 0
            score = {"inf": seen.astype(float), "tw": inwin.astype(float),
                     "recency0.15": np.where(inwin, recency, 0.0), "lr": np.where(seen, recency, 0.0)}
            o = out[u]
            for name in METHODS:
                a, b = ranks(score[name], valid)
                o[name].append((1.0 / (0.5 * (a + b) + 1.0)).astype(np.float32))
            o["lr_optimistic"].append((1.0 / (a + 1.0)).astype(np.float32))   # a, b are lr's ranks here
            o["lr_pessimistic"].append((1.0 / (b + 1.0)).astype(np.float32))
            o["seen"].append(seen[:, 0])
            o["same_time"].append(T[end - 1] == T[i])                # memory holds edges from the query's own time
            o["same_time_pair"].append(seen[:, 0] & (last[:, 0] == T[i]))   # ... and the true pair itself
        if verbose and (c0 // chunk) % 10 == 0:
            print(f"  {c0 + m:,}/{len(test):,} queries | {time.time() - start:.0f}s", flush=True)
    return {u: {k: np.concatenate(v) for k, v in d.items()} for u, d in out.items()}


def summarise(res):
    rows = []
    for u, r in res.items():
        s = r["seen"]
        avg = lambda x: float(np.mean(x, dtype=np.float64)) if len(x) else float("nan")
        row = {"update": u, "n_queries": len(s), "recurring_share": avg(s),
               "same_time": avg(r["same_time"]), "same_time_pair": avg(r["same_time_pair"])}
        row.update({k: avg(r[k]) for k in METHODS})
        row.update({"tw_recurring": avg(r["tw"][s]), "tw_novel": avg(r["tw"][~s]),
                    "lr_recurring": avg(r["lr"][s]), "lr_novel": avg(r["lr"][~s]),
                    "lr_optimistic": avg(r["lr_optimistic"]), "lr_pessimistic": avg(r["lr_pessimistic"])})
        rows.append(row)
    return rows


def show(rows):
    cols = ["recurring_share", "same_time", "same_time_pair"] + METHODS + ["lr_optimistic", "lr_pessimistic"]
    print(f"{'update':10s}" + "".join(f"{c:>16s}" for c in cols))
    for r in rows: print(f"{r['update']:10s}" + "".join(f"{r[c]:16.4f}" for c in cols))


def selftest():
    """Compare with a slow, independent dictionary version on random graphs with many equal timestamps."""
    for seed in range(6):
        g = np.random.default_rng(seed); n = 1500
        S, D = g.integers(0, 12, n), g.integers(12, 40, n)
        T = np.sort(g.integers(0, [40, 400, 5000][seed % 3], n)) + 1000
        train, test = np.arange(0, 1050), np.arange(1275, n)
        table = {k: g.choice(np.setdiff1d(np.arange(12, 45), [D[k]]), g.integers(5, 20), replace=False) for k in test}
        order = iter(test)
        res = evaluate(S, D, T, train, test, lambda s, d, t: [table[next(order)] for _ in s], chunk=64, verbose=False)
        W = RHO * float(T[train].max() - T[train].min())
        for u in UPDATES:
            for q, i in enumerate(test):
                if u == "edge": end = i
                elif u == "timestamp": end = sum(1 for x in T if x < T[i])
                else: k = int(u[5:]); end = test[0] + ((i - test[0]) // k) * k
                M = {}
                for e in range(end): M[(S[e], D[e])] = T[e]
                lo = T[end - 1] - W
                def sc(c, name):
                    x = M.get((S[i], c))
                    if x is None or (name in ("tw", "recency0.15") and x < lo): return -1
                    return 1 if name in ("inf", "tw") else x
                for name in METHODS:
                    y = sc(D[i], name); z = [sc(c, name) for c in table[i]]
                    rank = 1 + sum(v > y for v in z) + 0.5 * sum(v == y for v in z)
                    assert abs(res[u][name][q] - 1 / rank) < 1e-6, (seed, u, name, q)
                assert res[u]["seen"][q] == ((S[i], D[i]) in M)
                assert res[u]["same_time"][q] == (T[i] in T[:end])
                assert res[u]["same_time_pair"][q] == (M.get((S[i], D[i])) == T[i])
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=list(PAPER)); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: selftest()
    if not a.data: return
    import redgebank
    ds, _ = redgebank.load(a.data, f"{REPO}/third_party/TGB")
    ds.load_test_ns(); d = ds.full_data
    train, test = np.where(ds.train_mask)[0], np.where(ds.test_mask)[0]
    neg_fn = lambda s, dd, t: ds.negative_sampler.query_batch(s, dd, t, split_mode="test")
    # tgbl-wiki has about 1,000 candidates per query, so it needs smaller chunks
    res = evaluate(d["sources"], d["destinations"], d["timestamps"], train, test, neg_fn,
                   chunk=2000 if a.data == "tgbl-wiki" else 20000)
    rows = summarise(res)
    print(f"\n{a.data}: test MRR by memory update"); show(rows)

    print("\nbatch200 against the paper")
    b = next(r for r in rows if r["update"] == "batch200"); ok = True
    for name, want in zip(["inf", "tw", "lr", "recurring_share"], PAPER[a.data]):
        good = abs(b[name] - want) < 1e-4; ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {name}: {b[name]:.4f} (paper {want:.4f})")

    folder = f"{REPO}/results/update_frequency"; os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/{a.data}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset"] + list(rows[0])); w.writeheader()
        for r in rows: w.writerow({"dataset": a.data, **{k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}})
    np.savez_compressed(f"{folder}/{a.data}_perquery.npz", **{f"{u}_{k}": v for u, r in res.items() for k, v in r.items()})
    print(f"saved results/update_frequency/{a.data}.csv")
    if not ok: sys.exit("FAIL: batch200 does not match the paper. Stop and find the cause.")


if __name__ == "__main__":
    main()
