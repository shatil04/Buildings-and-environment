"""Summarise sensitivity and convergence runs (simulate2.py outputs) with the same
allocation analysis as the main results; also the imperfect-knowledge test with
the 1R1C curves as the planner's model and the five-node curves as the truth."""
import json, numpy as np
from pathlib import Path
import analyse2 as B

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "out"
EP = ["HOU-A", "HOU-B", "PHX", "CHI"]
VAR = ["5R1C", "NOCAP", "LATENT", "CLO25", "CLO50", "MET10", "MET13", "BODY1", "BODY2", "BODY3",
       "HH", "LINK1", "LINK2", "LINK3", "STOCK2"]

def slim(s):
    return {"gain": s["gain"], "rho": s["rho"], "mig": s["mig"],
            "out": {c: {"SR": s["out"][c]["SR"], "HI": s["out"][c]["HI"], "H38": s["out"][c]["H38"],
                        "SW": s["out"][c]["SW"], "used": s["out"][c].get("used"),
                        "budget": s["out"][c].get("budget")} for c in s["out"]}}

sens, conv, imp = {}, {}, {}
for ep in EP:
    sens[ep] = {"BASE": slim(B.case(B.load(ep)))}
    for v in VAR:
        f = ROOT / "work" / f"curves_{ep}-{v}.npz"
        if f.exists():
            sens[ep][v] = slim(B.case(B.load(f"{ep}-{v}")))
    f = ROOT / "work" / f"curves_{ep}-L17.npz"
    if f.exists():
        conv[ep] = {}
        for L in [9, 17]:
            conv[ep][str(L)] = slim(B.case(B.load(f"{ep}-L17", levels=L)))
    f = ROOT / "work" / f"curves_{ep}-5R1C.npz"
    if f.exists():
        Dp, Dt = B.load(ep), B.load(f"{ep}-5R1C"); n = len(Dt["E"]); idx = np.arange(n)
        al = {c: np.array(B.case(Dp, curs=[c])["alloc"][c]) for c in B.CUR}
        orc = {c: np.array(B.case(Dt, curs=[c])["alloc"][c]) for c in B.CUR}
        bud = 0.45 * Dt["E"][:, -1].sum()
        imp[ep] = {"real": slim(B.summarise(Dt, idx, al)), "oracle": slim(B.summarise(Dt, idx, orc)),
                   "E_over_budget": {c: float(Dt["E"][idx, al[c]].sum() / bud - 1) for c in B.CUR}}
json.dump(sens, open(OUT / "rev_sensitivity.json", "w"))
json.dump(conv, open(OUT / "rev_convergence.json", "w"))
json.dump(imp, open(OUT / "rev_imperfect_5r1c.json", "w"))
for ep in sens:
    for v, s in sens[ep].items():
        g = s["gain"]
        print(f"{ep:6s} {v:7s} M4 li {g['M4_M1_lowinc']:+.2f} 65+ {g['M4_M1_age65']:+.2f} M3 li {g['M3_M1_lowinc']:+.2f} "
              f"rho14 {s['rho']['M1-M4']:.2f} SR li M1 {s['out']['M1']['SR']['lowinc']:.1f} "
              f"HI M1 {s['out']['M1']['HI']['all']:.1f} M4 {s['out']['M4']['HI']['all']:.1f}", flush=True)
for ep in conv:
    print(ep, {L: round(c["gain"]["M4_M1_lowinc"], 3) for L, c in conv[ep].items()})
for ep in imp:
    print(ep, "1R1C plan on 5R1C truth: M4 li real", round(imp[ep]["real"]["gain"]["M4_M1_lowinc"], 2),
          "oracle", round(imp[ep]["oracle"]["gain"]["M4_M1_lowinc"], 2), "E/budget-1", {c: round(v, 3) for c, v in imp[ep]["E_over_budget"].items()})
