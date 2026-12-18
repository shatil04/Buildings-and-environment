"""
Stage 4 (extended). Allocation analyses added in revision.

  * service floor eps for zero service (welfare finite for eta >= 1), with the
    homes that have zero service at every level reported as a group
  * negative service from non-monotone responses clipped to zero
  * M4 normalised by the stock maximum (main), the 95th percentile, a fixed
    100 C h reference, or the maximum pooled over the three cities
  * costs rounded up to the grid so that every allocation respects the budget;
    energy used and unused budget reported; grid 0.5, 0.25, 0.1 kWh
  * costs that include the spin-up day, or that are electricity at an outdoor
    temperature dependent COP; aggregate electric peak of each allocation
  * an M4 allocation with an indoor safety constraint (heat-index danger hours)
  * allocation from imperfect response curves evaluated on the true curves
  * bootstrap with 1000 resamples and its stability; subsample stability
"""
import itertools, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUR = ["M1", "M2", "M3", "M4"]
CITY = {"HOU-A": "HOU", "HOU-B": "HOU", "PHX": "PHX", "CHI": "CHI"}

def city_of(run): return run.split("-")[0] if not run.startswith("HOU") else "HOU"

def load(run, levels=None):
    """Curves of a run, with strain relative to each person's usual core temperature."""
    D = dict(np.load(ROOT / "work" / f"curves_{run}.npz", allow_pickle=True))
    D = {k: v for k, v in D.items() if k != "cfg"}
    if "base_core" in D:
        base = D["base_core"]
    else:
        base = np.load(ROOT / "work" / f"core_base_{city_of(run)}.npy")[:len(D["E"])]
    core = D["core"].astype(float)
    D["SR"] = np.clip(core - base[:, None, None], 0, None).sum(2)
    D["SR05"] = np.clip(core - base[:, None, None] - 0.5, 0, None).sum(2)
    if levels is not None:
        L = len(D["LEVELS"]); step = (L - 1) // (levels - 1)
        sel = np.arange(0, L, step)
        for k, v in list(D.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] == L: D[k] = v[:, sel]
        D["LEVELS"] = D["LEVELS"][sel]
    return D

def service(D, cur, sk="SR", norm="max", ref=None):
    if cur == "M1":
        base = D["E"][:, -1:]; g = D["E"] / np.maximum(base, 1e-9); g[base[:, 0] < 1e-9] = 1.0
        return np.clip(g, 0, 1)
    X = D["DH"] if cur == "M2" else D[sk]
    if cur == "M4":
        if norm == "max": R = float(X[:, 0].max())
        elif norm == "p95": R = float(np.percentile(X[:, 0], 95))
        elif norm == "fixed": R = 100.0
        else: R = float(ref)
        return np.clip(1.0 - X / max(R, 1e-9), 0, 1)
    base = X[:, :1]; g = np.clip((base - X) / np.maximum(base, 1e-9), 0, 1); g[base[:, 0] < 1e-9] = 1.0
    return g

def welfare(x, eta, eps):
    x = np.clip(x, eps, 1.0)
    return np.log(x) if abs(eta - 1) < 1e-9 else x ** (1 - eta) / (1 - eta)

try:
    from numba import njit

    @njit(cache=True)
    def _dp(c, val, ok, B):
        n, L = c.shape
        dp = np.full(B + 1, -1e18); dp[0] = 0.0
        ch = np.zeros((n, B + 1), np.int16)
        best = np.empty(B + 1)
        for i in range(n):
            best[:] = -1e18
            for b in range(B + 1):
                for j in range(L):
                    if not ok[i, j]: continue
                    cj = c[i, j]
                    if cj > b: continue
                    v = dp[b - cj] + val[i, j]
                    if v > best[b]:
                        best[b] = v; ch[i, b] = j
            dp[:] = best
        return dp, ch
    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False

def solve(cost, val, budget, grid=0.5, allowed=None):
    """Optimal solution of the discretised multiple-choice knapsack by dynamic
    programming; costs rounded UP to the grid so that the allocation never
    exceeds the budget. Returns the chosen level of each item."""
    c = np.ceil(cost / grid - 1e-9).astype(int)
    B = int(np.floor(budget / grid + 1e-9)); n, L = c.shape
    if _HAVE_NUMBA:
        ok = np.ones((n, L), np.bool_) if allowed is None else np.asarray(allowed, np.bool_)
        dp, ch = _dp(c.astype(np.int64), np.ascontiguousarray(val, np.float64), ok, B)
        b = int(np.argmax(dp)); lev = np.zeros(n, int)
        if dp[b] < -1e17: raise ValueError("infeasible")
        for i in range(n - 1, -1, -1):
            lev[i] = ch[i, b]; b -= c[i, lev[i]]
        return lev
    dp = np.full(B + 1, -1e18); dp[0] = 0.0
    ch = np.zeros((n, B + 1), np.int16)
    for i in range(n):
        best = np.full(B + 1, -1e18); bj = np.zeros(B + 1, np.int16)
        for j in range(L):
            if allowed is not None and not allowed[i, j]: continue
            cj = c[i, j]
            if cj > B: continue
            cand = np.full(B + 1, -1e18); cand[cj:] = dp[:B + 1 - cj] + val[i, j]
            u = cand > best; best[u] = cand[u]; bj[u] = j
        dp, ch[i] = best, bj
    b = int(np.argmax(dp)); lev = np.zeros(n, int)
    if dp[b] < -1e17: raise ValueError("infeasible")
    for i in range(n - 1, -1, -1):
        lev[i] = ch[i, b]; b -= c[i, lev[i]]
    return lev

def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(x, kind="stable")).astype(float) for x in (a, b))
    ra -= ra.mean(); rb -= rb.mean(); den = np.sqrt((ra @ ra) * (rb @ rb))
    return float(ra @ rb / den) if den > 0 else 1.0

def migration(a, b):
    qa = np.digitize(a, np.quantile(a, [.25, .5, .75])); qb = np.digitize(b, np.quantile(b, [.25, .5, .75]))
    return float((qa != qb).mean())

def groups(D, idx):
    d = D["d"][idx]; age = D["age"][idx]
    return {"lowinc": d >= 0.799, "poverty": d >= 0.999, "age65": age >= 65, "all": np.ones(len(idx), bool)}

def allocate(D, idx, cur, eta=2.0, bf=0.45, grid=0.5, eps=1e-4, norm="max", ref=None,
             cost=None, sk="SR", allowed=None):
    C = D["E"] if cost is None else cost
    FULL = C[idx, -1].sum()
    v = welfare(service(D, cur, sk, norm, ref)[idx], eta, eps)
    lev = solve(C[idx], v, bf * FULL, grid, None if allowed is None else allowed[idx])
    return lev, float(C[idx, lev].sum()), float(bf * FULL)

def summarise(D, idx, al, used=None, budget=None, keys=("SR", "H38", "SW", "HI", "PK")):
    g = groups(D, idx); out = {}
    for c, lev in al.items():
        o = {}
        for h in keys:
            if h not in D: continue
            y = D[h][idx, lev]
            o[h] = {k: float(y[m].mean()) for k, m in g.items() if m.any()}
            o[h]["median"] = float(np.median(y)); o[h]["max"] = float(y.max())
        o["E"] = float(D["E"][idx, lev].sum())
        if used is not None: o["used"] = used[c]; o["budget"] = budget[c]; o["unused"] = budget[c] - used[c]
        out[c] = o
    rho = {f"{a}-{b}": spearman(al[a], al[b]) for a, b in itertools.combinations(al, 2)}
    mig = {f"{a}-{b}": migration(al[a], al[b]) for a, b in itertools.combinations(al, 2)}
    def gain(new, ref, gr):
        a, b = out[ref]["SR"].get(gr), out[new]["SR"].get(gr)
        return None if not a else (a - b) / a
    gains = {f"{n}_{r}_{gr}": gain(n, r, gr) for n in ["M3", "M4"] for r in ["M1"] for gr in ["lowinc", "age65", "all"]
             if n in out and r in out}
    return {"out": out, "rho": rho, "mig": mig, "gain": gains, "n": int(len(idx)),
            "group_n": {k: int(v.sum()) for k, v in g.items()}}

def case(D, idx=None, **kw):
    idx = np.arange(len(D["E"])) if idx is None else idx
    al, used, bud = {}, {}, {}
    curs = kw.pop("curs", CUR)
    for c in curs:
        al[c], used[c], bud[c] = allocate(D, idx, c, **kw)
    s = summarise(D, idx, al, used, bud); s["alloc"] = {c: al[c].tolist() for c in curs}
    return s

def zero_service(D, eps_list=(1e-2, 1e-3, 1e-4, 1e-6)):
    """Homes whose service is zero at every level, and invariance of the allocation to eps."""
    res = {"zero_all_levels": {c: int((service(D, c).max(1) <= 0).sum()) for c in CUR},
           "zero_cost_all_levels": int((D["E"][:, -1] < 1e-9).sum())}
    base = case(D, eps=1e-4)
    for e in eps_list:
        s = case(D, eps=e)
        res[f"eps_{e:g}"] = {c: {"same_alloc": float(np.mean(np.array(s["alloc"][c]) == np.array(base["alloc"][c]))),
                                 "SR_lowinc": s["out"][c]["SR"]["lowinc"]} for c in CUR}
    # negative service before clipping (non-monotone responses)
    neg = {}
    for c in ["M2", "M3"]:
        X = D["DH"] if c == "M2" else D["SR"]; base0 = X[:, :1]
        raw = (base0 - X) / np.maximum(base0, 1e-9)
        neg[c] = {"cells": int((raw < -1e-9).sum()), "homes": int((raw < -1e-9).any(1).sum()),
                  "min": float(raw.min())}
    res["negative_service"] = neg
    return res

def cop(T):
    """Vapour-compression COP at outdoor temperature T (C): 3.0 at 35 C, 2.5 % per K."""
    return np.clip(3.0 * (1 - 0.025 * (T - 35.0)), 1.5, 5.0)

def electricity(run, D, Q, meta):
    F = np.load(ROOT / "work" / f"forcing_{run.split('-UQ')[0].split('-FAN')[0]}.npz")
    T = F["T_out"]
    evap = np.array([m["HVAC Cooling Type"] == "Evaporative or Swamp Cooler" for m in meta])
    COP = np.where(evap[:, None], 10.0, cop(T)[None, :])           # (n, 96)
    Pel = Q / COP[:, None, :]                                       # kW_e, (n, L, 96)
    return Pel

def peak(Pel, idx, lev):
    agg = Pel[idx, lev, 24:].sum(0)
    return float(agg.max()), float(agg.sum())
