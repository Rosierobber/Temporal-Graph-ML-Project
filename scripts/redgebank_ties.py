import numpy as np
import redgebank

def evaluate_ties(ds, ev, split, rho, kappa, mode, batch=200):
    """Same loop as redgebank.evaluate, plus tie bookkeeping.
    tie_negs[i] = number of negatives whose score equals the true destination's score.
    true_sc[i]  = the true destination's score (0 means not remembered)."""
    d = ds.full_data; S, D, T = d["sources"], d["destinations"], d["timestamps"]
    tr = np.where(ds.train_mask)[0]; va = np.where(ds.val_mask)[0]; te = np.where(ds.test_mask)[0]
    if not getattr(ds, "_ns_" + split, False):
        (ds.load_val_ns if split == "val" else ds.load_test_ns)(); setattr(ds, "_ns_" + split, True)
    mem = redgebank.Memory(rho, kappa, mode); mem.init(S[tr], D[tr], T[tr])
    if split == "test":
        for b in range(0, len(va), batch):
            i = va[b:b + batch]; mem.update(S[i], D[i], T[i])
    idx = te if split == "test" else va
    s_, d_, t_ = S[idx], D[idx], T[idx]
    ns = ds.negative_sampler
    rr, seen, tie_negs, true_sc = [], [], [], []
    for b in range(0, len(idx), batch):
        sb, db, tb = s_[b:b + batch], d_[b:b + batch], t_[b:b + batch]
        negs = ns.query_batch(sb, db, tb, split_mode=split)
        for j in range(len(sb)):
            cands = np.concatenate([[db[j]], negs[j]])
            sc = mem.score(int(sb[j]), cands, float(tb[j]))
            seen.append((int(sb[j]), int(db[j])) in mem.M)
            tie_negs.append(int((sc[1:] == sc[0]).sum())); true_sc.append(float(sc[0]))
            rr.append(ev.eval({"y_pred_pos": np.array([sc[0]]), "y_pred_neg": sc[1:],
                               "eval_metric": ["mrr"]})["mrr"])
        mem.update(sb, db, tb)
    return dict(rr=np.array(rr), seen=np.array(seen),
                tie_negs=np.array(tie_negs), true_sc=np.array(true_sc))

def summarize(tie_negs, true_sc):
    """group size = true destination + the negatives tied with it."""
    out = []
    for name, m in [("all", np.ones(len(tie_negs), bool)),
                    ("true_dest_remembered", true_sc > 0),
                    ("true_dest_not_remembered", true_sc == 0)]:
        t = tie_negs[m]; tied = t >= 1
        out.append(dict(subset=name, n_queries=int(m.sum()),
                        share_tied=float(tied.mean()) if m.sum() else float("nan"),
                        mean_group_size=float(t[tied].mean() + 1) if tied.any() else float("nan")))
    return out
