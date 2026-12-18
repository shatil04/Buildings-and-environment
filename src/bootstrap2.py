"""
Bootstrap over dwellings (1000 resamples) for the main allocation results, with
every resample re-solved under all four currencies. Saves each resample's
statistics so that interval stability can be shown for 50, 200, 500 and 1000
resamples.

    python src/bootstrap2.py --runs HOU-A HOU-B PHX CHI --nboot 1000
"""
import argparse, itertools, time
import numpy as np
from pathlib import Path
import analyse2 as B

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [f"{a}-{b}" for a, b in itertools.combinations(B.CUR, 2)]

def stats(D, ix):
    s = B.case(D, idx=ix)
    row = {}
    for p in PAIRS: row[f"rho_{p}"] = s["rho"][p]; row[f"mig_{p}"] = s["mig"][p]
    for new in ["M3", "M4"]:
        for gr in ["lowinc", "age65", "all", "median", "poverty"]:
            a, b = s["out"]["M1"]["SR"].get(gr), s["out"][new]["SR"].get(gr)
            row[f"gain_{new}_M1_{gr}"] = np.nan if not a else (a - b) / a
    for c in B.CUR:
        for gr in ["lowinc", "age65", "all"]:
            row[f"SR_{c}_{gr}"] = s["out"][c]["SR"].get(gr, np.nan)
        row[f"HI_{c}_all"] = s["out"][c]["HI"]["all"]
    return row

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--nboot", type=int, default=1000); a = ap.parse_args()
    for run in a.runs:
        D = B.load(run); n = len(D["E"]); rng = np.random.default_rng(11)
        rows = []; t0 = time.time()
        for k in range(a.nboot):
            rows.append(stats(D, rng.integers(0, n, n)))
        keys = rows[0].keys()
        np.savez(ROOT / "out" / f"boot_{run}.npz", **{k: np.array([r[k] for r in rows]) for k in keys})
        g = np.array([r["gain_M4_M1_lowinc"] for r in rows])
        print(f"{run}: {a.nboot} resamples in {time.time()-t0:.0f}s; M4 vs M1 low income "
              f"{np.nanmean(g):.3f} [{np.nanpercentile(g,2.5):.3f}, {np.nanpercentile(g,97.5):.3f}]", flush=True)
