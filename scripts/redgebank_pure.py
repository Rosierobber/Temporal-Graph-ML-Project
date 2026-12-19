import numpy as np
import redgebank

class PureRecency(redgebank.Memory):
    """R-EdgeBank as described in the paper: score = last-seen time (shifted to be >= 1),
    unseen pair = 0 so it ranks last. No window, no decay, no parameters."""
    def __init__(self, rho=None, kappa=None, mode=None):
        super().__init__(1.0, 1.0, "inf")
    def init(self, s, d, t):
        super().init(s, d, t); self.t0 = float(t.min())
    def score(self, s, cands, t):
        out = np.zeros(len(cands), dtype=np.float64)
        for i, u in enumerate(cands.tolist()):
            lam = self.M.get((s, u))
            if lam is not None: out[i] = 1.0 + (lam - self.t0)
        return out
