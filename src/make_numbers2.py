"""LaTeX macros for every number added in revision (numbers_rev2.tex)."""
import json, re, subprocess
from collections import Counter
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "out"; MS = ROOT.parent / "manuscript_source"
EP = [("HOU-A", "HouA", "Houston~A"), ("HOU-B", "HouB", "Houston~B"), ("PHX", "Phx", "Phoenix"), ("CHI", "Chi", "Chicago")]
M = []
def mac(name, val): M.append(f"\\newcommand{{\\{name}}}{{{val}}}")
def pc(x): v = f"{100*x:.0f}"; v = v.lstrip("-") if float(v) == 0 else v; return v.replace("-", "$-$")
def rng(vals, unit="\\,\\%", d=0):
    lo, hi = min(vals), max(vals)
    f = (lambda x: pc(x)) if d == 0 else (lambda x: f"{x:.{d}f}".replace("-", "$-$"))
    return f"{f(lo)}--{f(hi)}{unit}" if f(lo) != f(hi) else f"{f(lo)}{unit}"

# donors
for c in ["HOU", "PHX", "CHI"]:
    meta = json.load(open(ROOT / "work" / f"stock_{c}_meta.json"))
    mac(f"don{c.lower()}", len({m["recs_doeid"] for m in meta}))
# household members (most susceptible adult) and children
import pandas as pd
_rc = pd.read_csv(ROOT / "data" / "recs2020_public_v7.csv", usecols=["DOEID", "NUMCHILD"]).set_index("DOEID")
for c, t in [("HOU", "Hou"), ("PHX", "Phx"), ("CHI", "Chi")]:
    b = np.load(ROOT / "work" / f"stock_{c}.npz", allow_pickle=True); h = np.load(ROOT / "work" / f"stock_{c}_HH.npz", allow_pickle=True)
    mac(f"hhch{t}", int((b["age"] != h["age"]).sum()))
    meta = json.load(open(ROOT / "work" / f"stock_{c}_meta.json"))
    mac(f"child{t}", f"{100*np.mean([_rc.loc[m['recs_doeid'], 'NUMCHILD'] > 0 for m in meta]):.0f}\\,\\%")
# representativeness
rep = json.load(open(OUT / "rev_stock_representativeness.json"))
mac("repwithin", sum(v["tvd"] <= v["null_p95"] for c in rep for v in rep[c].values()))
# allocation checks
ac = json.load(open(OUT / "rev_alloc_checks.json"))
unused = [d["unused"] / d["budget"] for e, *_ in EP for d in ac[e]["main"]["out"].values()]
mac("unusedmax", f"{100*max(unused):.2f}")
main = [ac[e]["main"]["gain"]["M4_M1_lowinc"] for e, *_ in EP]
norm = [ac[e]["norm"][k]["gain"]["M4_M1_lowinc"] for e, *_ in EP for k in ac[e]["norm"]]
mac("gainRangeMain", rng(main)); mac("normRange", rng(norm))
spin = [ac[e]["spin"]["gain"]["M4_M1_lowinc"] for e, *_ in EP]; elec = [ac[e]["elec"]["gain"]["M4_M1_lowinc"] for e, *_ in EP]
mac("spinRange", rng(spin)); mac("elecRange", rng(elec))
mac("spinThreeHouB", pc(ac["HOU-B"]["spin"]["gain"]["M3_M1_lowinc"]))
peak = [ac[e]["peak"]["M4"][0] / ac[e]["peak"]["M1"][0] - 1 for e, *_ in EP]
mac("peakMax", f"{100*max(abs(x) for x in peak):.0f}")
conv = json.load(open(OUT / "rev_convergence.json")) if (OUT / "rev_convergence.json").exists() else {}
diffs = [abs(ac[e]["grid"][g]["gain"]["M4_M1_lowinc"] - ac[e]["main"]["gain"]["M4_M1_lowinc"]) for e, *_ in EP for g in ac[e]["grid"]]
for e in conv:
    for L in ["17"]:
        diffs.append(abs(conv[e][L]["gain"]["M4_M1_lowinc"] - conv[e]["9"]["gain"]["M4_M1_lowinc"]))
mac("convMax", f"{100*max(diffs):.0f}")
# absolute strain
for e, t, _ in EP:
    o = ac[e]["main"]["out"]
    mac(f"liOne{t}", f"{o['M1']['SR']['lowinc']:.1f}"); mac(f"liFour{t}", f"{o['M4']['SR']['lowinc']:.1f}")
# safety and imperfect knowledge
si = json.load(open(OUT / "rev_safety_imperfect.json")); CAP = "6"; mac("hicap", CAP)
s = si["safety"]["HOU-A"][CAP]
mac("safeLiHouA", f"{s['SR']['M4S']['lowinc']:.1f}"); mac("safeLiOneHouA", f"{s['SR']['M1']['lowinc']:.1f}")
mac("safeLiFourHouA", f"{s['SR']['M4']['lowinc']:.1f}"); mac("safeHiHouA", f"{s['HI']['M4S']['all']:.1f}")
mac("safeHiOneHouA", f"{s['HI']['M1']['all']:.1f}"); mac("safeHiFourHouA", f"{s['HI']['M4']['all']:.1f}")
keep = []; exc = []
for e, *_ in EP:
    s = si["safety"][e][CAP]; a, b, c = s["SR"]["M1"]["lowinc"], s["SR"]["M4"]["lowinc"], s["SR"]["M4S"]["lowinc"]
    keep.append((a - c) / (a - b)); exc.append(s["exceed"]["M4S"])
mac("safeKeepRange", rng(keep)); mac("safeExceedRange", f"{min(exc)}--{max(exc)}")
im = si["imperfect"]
mac("impRealA", pc(im["plan_UQ_true_base"]["real"]["gain"]["M4_M1_lowinc"]))
mac("impOracleA", pc(im["plan_UQ_true_base"]["oracle"]["gain"]["M4_M1_lowinc"]))
mac("impRealB", pc(im["plan_base_true_UQ"]["real"]["gain"]["M4_M1_lowinc"]))
mac("impOracleB", pc(im["plan_base_true_UQ"]["oracle"]["gain"]["M4_M1_lowinc"]))
ev = [abs(v) for k in im for v in im[k]["E_over_budget"].values()]
im5 = json.load(open(OUT / "rev_imperfect_5r1c.json")) if (OUT / "rev_imperfect_5r1c.json").exists() else {}
ev += [abs(v) for e in im5 for v in im5[e]["E_over_budget"].values()]
mac("impEover", f"{100*max(ev):.0f}")
_e5 = [e for e, *_ in EP if e in im5]
def _lst(xs): return (", ".join(xs[:-1]) + " and " + xs[-1]) if len(xs) > 1 else xs[0]
mac("impFiveReal", _lst([pc(im5[e]["real"]["gain"]["M4_M1_lowinc"]) for e in _e5]) + "\\,\\%")
mac("impFiveOracle", _lst([pc(im5[e]["oracle"]["gain"]["M4_M1_lowinc"]) for e in _e5]) + "\\,\\%")
mac("impFiveRuns", _lst([lab for e, _, lab in EP if e in im5]))
# benchmark
bm = json.load(open(OUT / "rev_benchmark_5r1c.json"))
mac("benchRmseFree", rng([bm[e]["0.0"]["rmse_med"] for e, *_ in EP], "", 1))
mac("benchBiasFree", rng([bm[e]["0.0"]["bias_med"] for e, *_ in EP], "", 1))
mac("benchRankPhx", f"{bm['PHX']['0.0']['dh_rank']:.2f}")
mac("benchRmseCool", rng([bm[e]["1.0"]["rmse_med"] for e, *_ in EP], "", 1))
# bootstrap stability and subsamples
st = []
for e, *_ in EP:
    z = np.load(OUT / f"boot_{e}.npz")
    for k in ["gain_M4_M1_lowinc", "gain_M3_M1_lowinc", "gain_M4_M1_age65"]:
        v = z[k]
        for q in [2.5, 97.5]:
            st.append(abs(np.nanpercentile(v[:500], q) - np.nanpercentile(v, q)))
mac("bootStab", f"{100*max(st):.0f}")
mac("bootStabUnit", "percentage point" if round(100*max(st)) == 1 else "percentage points")
sub = json.load(open(OUT / "rev_subsample.json"))
mac("subPosMin", f"{100*min(sub[e]['150']['M4_li'][3] for e, *_ in EP):.0f}")
_pm = min(sub[e][m]['M4_li'][3] for e, *_ in EP for m in ['150', '225'])
mac("subPosText", "every subsample" if _pm >= 0.9995 else f"at least {100*_pm:.0f}\\,\\% of subsamples")
mac("subDiffMax", f"{100*max(abs(sub[e][m]['M4_li'][0]-ac[e]['main']['gain']['M4_M1_lowinc']) for e, *_ in EP for m in ['150','225']):.0f}")
# JOS-3 patch check
pt = json.load(open(OUT / "rev_jos3_patch_check.json")); d = np.array([r[5] for r in pt])
mac("patchN", len(pt)); mac("patchMax", f"{d.max():.2f}"); mac("patchMed", f"{np.median(d):.2f}")

# sensitivity paragraphs
sens = json.load(open(OUT / "rev_sensitivity.json")) if (OUT / "rev_sensitivity.json").exists() else {}
def g(e, v, k="M4_M1_lowinc"): return sens[e][v]["gain"][k]
def have(v): return [e for e, *_ in EP if e in sens and v in sens[e]]
parts = []
if have("5R1C"):
    es = have("5R1C")
    parts.append("With the five-node building model and the radiant temperature it predicts, the heat-burden "
                 f"currency reduced low-income strain relative to energy sharing by {rng([g(e,'5R1C') for e in es])} "
                 f"across the episodes (main analysis {rng([g(e,'BASE') for e in es])}), and the strain-averted "
                 f"currency by {rng([g(e,'5R1C','M3_M1_lowinc') for e in es])}.")
for v, lab in [("NOCAP", "Removing the indoor humidity limit"), ("LATENT", "Replacing it by an hourly moisture balance with latent loads")]:
    es = have(v)
    if es:
        parts.append(f"{lab} gave {rng([g(e,v) for e in es])} for the heat-burden currency and "
                     f"{rng([g(e,v,'M3_M1_lowinc') for e in es])} for the strain-averted currency.")
if parts:
    parts.append("In every variant the heat-burden allocation again had more indoor heat-index danger hours than "
                 "energy sharing (Supplementary Table~S10).")
if have("5R1C") and "PHX" in [e for e in have("5R1C")]:
    mac("mainPhx", pc(g("PHX", "BASE"))); mac("fivePhx", pc(g("PHX", "5R1C")))
mac("bldParagraph", " ".join(parts) if parts else "[pending]")
parts = []
cm = [v for v in ["CLO25", "CLO50", "MET10", "MET13"] if have(v)]
if cm:
    vals = [g(e, v) for v in cm for e in have(v)]
    parts.append(f"Heavier clothing (0.5~clo) or higher activity (1.3~met) kept the heat-burden "
                 f"currency's low-income gain at {rng(vals)} in Houston~A.")
bd = [v for v in ["BODY1", "BODY2", "BODY3"] if have(v)]
if bd:
    vals = [g(e, v) for v in bd for e in have(v)]
    parts.append(f"With body characteristics redrawn (Houston~A), it was {rng(vals)}.")
if have("HH"):
    vals = [g(e, "HH") for e in have("HH")]; old = [g(e, "HH", "M4_M1_age65") for e in have("HH")]
    parts.append(f"With the most susceptible adult household member as the simulated occupant, it was "
                 f"{rng(vals)}, and {rng(old)} for households with an occupant aged 65 or over.")
lk = [v for v in ["LINK1", "LINK2", "LINK3"] if have(v)]
if lk:
    vals = [g(e, v) for v in lk for e in have(v)]
    parts.append(f"Redrawing the RECS linkage gave {rng(vals)}.")
if have("STOCK2"):
    mac("stockRange", ", ".join(f"{pc(g(e,'STOCK2'))}\\,\\% ({lab})" for e, _, lab in EP if e in have("STOCK2")))
    mac("stockMain", ", ".join(f"{pc(g(e,'BASE'))}\\,\\%" for e, _, lab in EP if e in have("STOCK2")))
if parts: parts[-1] = parts[-1][:-1] + " (Supplementary Table~S10)."
mac("occParagraph", " ".join(parts) if parts else "[pending]")

# response-only sentences
mac("hhSentence", ("The heat-burden currency's low-income gain was " + rng([g(e,'HH') for e in have('HH')]) + "."
                   if have("HH") else "[pending RECS microdata]"))
ds = []
if have("STOCK2"): ds.append(f"a second, independent 300-dwelling stock with its own linkage (M4 low-income gain {rng([g(e,'STOCK2') for e in have('STOCK2')])})")
if have("LINK1"): ds.append(f"the RECS linkage redrawn for the same dwellings ({rng([g(e,'LINK1') for e in have('LINK1')])})")
if have("BODY1"): ds.append(f"body characteristics redrawn in Houston~A ({rng([g(e,'BODY1') for e in have('BODY1')])})")
if have("HH"): ds.append(f"the most susceptible adult household member simulated in place of the householder ({rng([g(e,'HH') for e in have('HH')])}; occupants aged 65 or over {rng([g(e,'HH','M4_M1_age65') for e in have('HH')])})")
mac("drawSentence", ("In the main episode of each city we repeated the analysis with " + "; ".join(ds) +
                     ", against " + rng([g(e,'BASE') for e in ['HOU-A','PHX','CHI']]) + " in the main analysis (Section~4.7 \\at{lr:physres}; Supplementary Table~S10). Children are not simulated because JOS-3 is an adult model.") if ds else "[pending]")
_r = json.load(open(OUT / "recs_evidence.json")); _o = json.load(open(OUT / "recs_evidence_bootstrapCI.json"))
_d = max(abs(_r[k][g][i] - _o[k][g][i]) for k in ["HOTMA_by_FPL_US", "NOAC_by_FPL_US", "HOTMA_by_age_US"] for g in _r[k] for i in (1, 2))
mac("recsWeightSentence", f"now uses the 60 jackknife replicate weights, following EIA's guidance, for its 95\\,\\% intervals; the interval end points change by at most {_d:.1f} percentage points from the earlier bootstrap intervals, and no conclusion changes.")
REPO = "\\url{https://github.com/shatil04/Buildings-and-environment}"
mac("repoURL", REPO)
mac("repoSentence", "The code, derived data and supplementary tables are in a versioned repository available to the reviewers: " + REPO + ".")
mac("wordcount", "[pending]")
(MS / "numbers_rev2.tex").write_text("\n".join(M) + "\n")
print("\n".join(M))
