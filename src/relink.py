"""
Alternative occupant sets for the same dwellings.

  LINK<k>  the RECS donor linkage redrawn with a different random seed (same
           rules as build_stock.py); body characteristics redrawn accordingly
  HH       the original donor, but the simulated occupant is the most
           heat-susceptible adult member: where the householder is under 65 and
           the household has a member aged 65 or over (NUMADULT2 > 0), that
           member (age 75, sex drawn at random) replaces the householder.
           Children are not simulated: JOS-3 is an adult model.

    python src/relink.py
"""
import json
import numpy as np
from pathlib import Path
import build_stock as BS

ROOT = Path(__file__).resolve().parents[1]
CITIES = BS.CITIES

def occupant_params(r, donor, P, i):
    """Occupant-dependent parameters, exactly as in build_stock.build."""
    nocc = int(max(1, donor.NHSLDMEM)); P["hhsize"][i] = nocc
    P["Qint"][i] = 80.0 + 60.0 * nocc
    P["age"][i] = int(np.clip(donor.HHAGE, 18, 90))
    P["sex"][i] = "female" if donor.HHSEX == 1 else "male"
    tset_f = donor.TEMPHOMEAC if donor.TEMPHOMEAC > 0 else 78.0
    P["Tset"][i] = float(np.clip((tset_f - 32) * 5 / 9, 20.0, 29.0))
    design = P["UA"][i] * 13.0 + P["Asol"][i] * 880 * 0.35 * 0.6 + P["Qint"][i]
    ct = r["HVAC Cooling Type"]
    if ct in ("Central AC", "Ducted Heat Pump", "Non-Ducted Heat Pump"): P["Qmax"][i] = min(design * 1.05, 21000.0)
    elif ct == "Room AC": P["Qmax"][i] = min(design * 1.05, 3500.0)
    elif ct == "Evaporative or Swamp Cooler": P["Qmax"][i] = min(design * 1.05, 6000.0)
    else: P["Qmax"][i] = 0.0

def body(P, rng):
    n = len(P["UA"]); sex = P["sex"]
    P["height"] = np.where(sex == "male", 1.75, 1.62) + rng.normal(0, 0.06, n)
    P["weight"] = np.where(sex == "male", 86, 74) + rng.normal(0, 12, n)
    P["fat"] = np.clip(np.where(sex == "male", 24, 34) + rng.normal(0, 4, n), 10, 45)

if __name__ == "__main__":
    import pandas as pd
    recs = BS.load_recs()
    extra = pd.read_csv(ROOT / "data" / "recs2020_public_v7.csv", usecols=["DOEID", "NUMADULT1", "NUMADULT2", "NUMCHILD"])
    recs = recs.merge(extra[[c for c in extra.columns if c == "DOEID" or c not in recs.columns]], on="DOEID")
    byid = recs.set_index("DOEID")
    for k, city in enumerate(CITIES):
        meta = json.load(open(ROOT / "work" / f"stock_{city}_meta.json"))
        base = dict(np.load(ROOT / "work" / f"stock_{city}.npz", allow_pickle=True))
        n = len(base["UA"])
        for d in [1, 2]:
            rng = np.random.default_rng(5000 + 10 * k + d)
            P = {key: np.array(v, copy=True) for key, v in base.items()}
            P["sex"] = P["sex"].astype(object); match = np.zeros(n, int); ids = []
            for i, r in enumerate(meta):
                donor, lvl = BS.draw_donor(recs, CITIES[city]["state"], r["Geometry Building Type RECS"],
                                           r["Tenure"], r["Federal Poverty Level"], rng)
                occupant_params(r, donor, P, i); match[i] = lvl; ids.append(int(donor.DOEID))
            P["sex"] = P["sex"].astype(str); body(P, rng); P["match"] = match
            np.savez(ROOT / "work" / f"stock_{city}_LINK{d}.npz", **P)
            same = np.mean(np.array(ids) == np.array([m["recs_doeid"] for m in meta]))
            print(f"{city} LINK{d}: same donor {same:.0%}, exact match {(match==0).mean():.0%}, "
                  f"65+ {(P['age']>=65).mean():.0%}, Tset med {np.median(P['Tset']):.1f}", flush=True)
        # most susceptible adult member
        rng = np.random.default_rng(6000 + k)
        P = {key: np.array(v, copy=True) for key, v in base.items()}; P["sex"] = P["sex"].astype(object)
        changed = 0; has_old = np.zeros(n, bool); has_child = 0
        for i, r in enumerate(meta):
            dn = byid.loc[r["recs_doeid"]]
            has_old[i] = (dn.NUMADULT2 > 0) or (dn.HHAGE >= 65)
            has_child += int(dn.NUMCHILD > 0)
            if dn.HHAGE < 65 and dn.NUMADULT2 > 0:
                P["age"][i] = 75; P["sex"][i] = "female" if rng.random() < 0.5 else "male"; changed += 1
        P["sex"] = P["sex"].astype(str)
        newbody = {key: np.array(base[key], copy=True) for key in ["height", "weight", "fat"]}
        tmp = {"UA": P["UA"], "sex": P["sex"]}; body(tmp, rng)
        ch = np.array([P["age"][i] == 75 and base["age"][i] != 75 for i in range(n)])
        for key in ["height", "weight", "fat"]: P[key] = np.where(ch, tmp[key], newbody[key])
        np.savez(ROOT / "work" / f"stock_{city}_HH.npz", **P)
        print(f"{city} HH: occupant replaced in {changed} homes; households with a member 65+ {has_old.mean():.0%}; "
              f"with children {has_child/n:.0%}", flush=True)
