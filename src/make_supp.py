"""Supplementary Tables S8-S14 (revision analyses) from the analysis outputs."""
import json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "out"; MS = ROOT.parent / "manuscript_source"
EP = [("HOU-A", "Houston A"), ("HOU-B", "Houston B"), ("PHX", "Phoenix"), ("CHI", "Chicago")]

def pc(x, d=0):
    if x is None or (isinstance(x, float) and np.isnan(x)): return "--"
    v = f"{100*x:.{d}f}"
    if float(v) == 0: v = v.lstrip("-")
    return "$-$" + v[1:] if v.startswith("-") else v
def fx(x, d=2):
    if x is None: return "--"
    v = f"{x:.{d}f}"
    return "$-$" + v[1:] if v.startswith("-") else v

def table(label, caption, colspec, header, rows, size="\\small"):
    return ("\\begin{table}[h]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label + "}\n" + size + "\n"
            "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}{" + colspec + "}\n\\toprule\n" + header +
            "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\end{adjustbox}\n\\end{table}\n")

T = []
# ---------------- S8 representativeness
rep = json.load(open(OUT / "rev_stock_representativeness.json"))
names = {"Vintage": "Vintage", "Geometry Building Type RECS": "Building type", "Geometry Floor Area": "Floor area",
         "Insulation Wall": "Wall insulation", "Insulation Ceiling": "Ceiling insulation", "Windows": "Glazing",
         "Infiltration": "Airtightness", "HVAC Cooling Type": "Cooling type", "Federal Poverty Level": "Poverty band",
         "Tenure": "Tenure"}
rows = []
for a, nm in names.items():
    cells = []
    for c in ["HOU", "PHX", "CHI"]:
        r = rep[c][a]; flag = "$^{*}$" if r["tvd"] > r["null_p95"] else ""
        cells.append(f"{r['tvd']:.3f}{flag} & {r['null_p95']:.3f}")
    rows.append(f"{nm} & " + " & ".join(cells) + " \\\\")
T.append(table("tab:rep", "Representativeness of the 300-dwelling stocks. Total-variation distance (TVD) "
               "between each stock and a reference sample of about 3600 occupied dwellings drawn from the same "
               "county with the same sampler, and the 95th percentile of the TVD of random 300-dwelling samples "
               "of the reference (300 draws). $^{*}$: TVD above that percentile.",
               "@{}lrrrrrr@{}",
               "& \\multicolumn{2}{c}{Houston} & \\multicolumn{2}{c}{Phoenix} & \\multicolumn{2}{c}{Chicago} \\\\\n"
               "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nCharacteristic & TVD & P95 & TVD & P95 & TVD & P95",
               rows))

# ---------------- S9 allocation problem checks
ac = json.load(open(OUT / "rev_alloc_checks.json"))
conv = json.load(open(OUT / "rev_convergence.json")) if (OUT / "rev_convergence.json").exists() else {}
rows = []
def arow(lab, d, r, extra=""):
    g = d["gain"]; u = max(d["out"][c]["unused"] / d["out"][c]["budget"] for c in d["out"]) if "unused" in d["out"]["M1"] else None
    return (f"{lab} & {pc(g['M3_M1_lowinc'])} & {pc(g['M4_M1_lowinc'])} & {pc(g['M4_M1_age65'])} & "
            f"{fx(d['rho']['M1-M4'])} & {('--' if u is None else f'{100*u:.2f}')} \\\\")
for r, lab in EP:
    a = ac[r]
    rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{lab}}}}} \\\\")
    rows.append(arow("\\quad Main analysis (9 levels, 0.5 kWh, $\\varepsilon=10^{-4}$)", a["main"], r))
    same = all(v[c]["same_alloc"] == 1.0 for k, v in a["zero"].items() if k.startswith("eps") for c in v)
    rows.append(f"\\quad $\\varepsilon=10^{{-2}}\\ldots10^{{-6}}$ & \\multicolumn{{5}}{{l}}{{{'allocations identical to the main analysis' if same else 'allocations differ'}}} \\\\")
    for nm, lab2 in [("p95", "M4 normalised by 95th percentile"), ("fixed", "M4 normalised by \\SI{100}{\\degree C\\,h}"),
                     ("pooled", "M4 normalised by pooled maximum")]:
        d = a["norm"][nm]; g = d["gain"]
        rows.append(f"\\quad {lab2} & -- & {pc(g['M4_M1_lowinc'])} & {pc(g['M4_M1_age65'])} & {fx(d['rho']['M1-M4'])} & -- \\\\")
    for gname, lab2 in [("0.25", "Grid \\SI{0.25}{kWh}"), ("0.1", "Grid \\SI{0.1}{kWh}")]:
        rows.append(arow("\\quad " + lab2, a["grid"][gname], r))
    if r in conv:
        for L in ["17"]:
            if L in conv[r]: rows.append(arow(f"\\quad {L} cooling levels", conv[r][L], r))
    rows.append(arow("\\quad Costs include spin-up day", a["spin"], r))
    rows.append(arow("\\quad Costs as electricity (COP by $T_\\mathrm{out}$)", a["elec"], r))
    pk = a["peak"]
    rows.append(f"\\quad Electric peak (kW): M1 {pk['M1'][0]:.0f}, M2 {pk['M2'][0]:.0f}, M3 {pk['M3'][0]:.0f}, "
                f"M4 {pk['M4'][0]:.0f}; unrestricted {a['peak_full'][0]:.0f} & & & & & \\\\[2pt]")
T.append(table("tab:allocchecks", "Sensitivity of the main results to the formulation of the allocation problem. "
               "Reduction in mean heat strain relative to M1 (\\%) for low-income households under M3 and M4 "
               "and for occupants aged 65+ under M4; rank correlation of the M1 and M4 allocations; largest "
               "unused budget over the four currencies (\\% of budget). Homes without cooling have zero M2 and "
               "M3 service at every level; their number is " +
               ", ".join(f"{ac[r]['zero']['zero_all_levels']['M2']} ({lab})" for r, lab in EP) + ". "
               "Negative service before clipping occurred in " +
               ", ".join(f"{ac[r]['zero']['negative_service']['M3']['cells']}" for r, _ in EP) +
               " dwelling-levels respectively (M3).",
               "@{}lrrrrr@{}", "& M3, low inc. & M4, low inc. & M4, 65+ & $\\rho$(M1,M4) & Unused (\\%)", rows,
               size="\\footnotesize"))

# ---------------- S10 model and occupant sensitivity
sens = json.load(open(OUT / "rev_sensitivity.json")) if (OUT / "rev_sensitivity.json").exists() else {}
rows = []
order = [("BASE", "Main analysis"), ("5R1C", "Five-node building model, radiant temperature from surface"),
         ("NOCAP", "No indoor humidity limit"), ("LATENT", "Hourly moisture balance with latent loads"),
         ("CLO25", "Clothing 0.25 clo"), ("CLO50", "Clothing 0.50 clo"), ("MET10", "Activity 1.0 met"),
         ("MET13", "Activity 1.3 met"), ("BODY1", "Body characteristics redrawn"),
         ("BODY2", "Body characteristics redrawn (2)"), ("BODY3", "Body characteristics redrawn (3)"),
         ("HH", "Most susceptible adult member"), ("LINK1", "RECS linkage redrawn"),
         ("LINK2", "RECS linkage redrawn (2)"), ("LINK3", "RECS linkage redrawn (3)"),
         ("STOCK2", "Second, independent stock and linkage draw")]
for r, lab in EP:
    if r not in sens: continue
    rows.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{lab}}}}} \\\\")
    for v, vl in order:
        if v not in sens[r]: continue
        d = sens[r][v]; g = d["gain"]; o = d["out"]
        rows.append(f"\\quad {vl} & {o['M1']['SR']['lowinc']:.1f} & {pc(g['M3_M1_lowinc'])} & {pc(g['M4_M1_lowinc'])} & "
                    f"{pc(g['M4_M1_age65'])} & {fx(d['rho']['M1-M4'])} & {o['M1']['HI']['all']:.1f} & {o['M4']['HI']['all']:.1f} \\\\")
if rows:
    T.append(table("tab:sens", "Sensitivity of the main results to the building model, indoor environment and "
                   "occupant. M1 strain: mean heat strain of low-income households under energy sharing "
                   "(\\si{\\degree C\\,h}); reductions relative to M1 in \\%; HI: mean hours per home with indoor "
                   "heat index $\\ge$\\SI{39.4}{\\degree C} under M1 and M4. Strain in every variant is measured "
                   "against each occupant's usual core temperature computed under the same assumptions.",
                   "@{}lrrrrrrr@{}", "& M1 strain & M3, low inc. & M4, low inc. & M4, 65+ & $\\rho$(M1,M4) & HI M1 & HI M4",
                   rows, size="\\footnotesize"))

# ---------------- S11 benchmark
bm = json.load(open(OUT / "rev_benchmark_5r1c.json")); rows = []
for r, lab in EP:
    for lev, ll in [("0.0", "none"), ("0.5", "50\\,\\%"), ("1.0", "full")]:
        d = bm[r][lev]
        rows.append(f"{lab if ll=='none' else ''} & {ll} & {d['rmse_med']:.2f} & {d['rmse_p90']:.2f} & {fx(d['bias_med'])} & "
                    f"{fx(d['peak_diff_med'])} & {d['dh_ratio']:.2f} & {d['dh_rank']:.2f} & "
                    f"{('--' if ll=='none' else f'{d[chr(69)+chr(95)+chr(114)+chr(97)+chr(116)+chr(105)+chr(111)]:.2f}')} & {fx(d['mrt_minus_air_med'])} \\\\")
T.append(table("tab:bench", "Benchmark of the 1R1C dwelling model against an hourly five-node model of the "
               "ISO~13790/52016-1 type with the same inputs, for all 300 dwellings of each episode at three levels "
               "of available cooling. RMS: root-mean-square difference of hourly indoor air temperature (median "
               "and 90th percentile over dwellings, \\si{\\degree C}); bias and peak: median of five-node minus 1R1C "
               "mean and maximum (\\si{\\degree C}); DH: ratio of stock totals of degree-hours above "
               "\\SI{26}{\\degree C} (five-node/1R1C) and Spearman correlation of dwellings' degree-hours; energy: "
               "ratio of total cooling energy; MRT: median of surface-node minus air temperature (\\si{\\degree C}).",
               "@{}llrrrrrrrr@{}", "Episode & Cooling & RMS & RMS P90 & Bias & Peak & DH ratio & DH rank & Energy & MRT",
               rows, size="\\footnotesize"))

# ---------------- S12 bootstrap stability
rows = []
for r, lab in EP:
    z = np.load(OUT / f"boot_{r}.npz")
    for k, kl in [("gain_M4_M1_lowinc", "M4 vs M1, low income"), ("gain_M3_M1_lowinc", "M3 vs M1, low income"),
                  ("rho_M1-M4", "$\\rho$(M1,M4)")]:
        v = z[k]; cells = []
        for nb in [50, 200, 500, 1000]:
            w = v[:nb]
            cells.append(f"{pc(np.nanpercentile(w,2.5)) if 'gain' in k else fx(np.nanpercentile(w,2.5))}, "
                         f"{pc(np.nanpercentile(w,97.5)) if 'gain' in k else fx(np.nanpercentile(w,97.5))}")
        rows.append(f"{lab if k.startswith('gain_M4') else ''} & {kl} & " + " & ".join(f"[{c}]" for c in cells) + " \\\\")
T.append(table("tab:bootstab", "Stability of the 95\\,\\% bootstrap intervals with the number of resamples "
               "(the first 50, 200, 500 and all 1000 resamples of the same sequence). Gains in \\%.",
               "@{}llcccc@{}", "Episode & Statistic & 50 & 200 & 500 & 1000", rows, size="\\footnotesize"))

# ---------------- S13 subsamples
sub = json.load(open(OUT / "rev_subsample.json")); rows = []
for r, lab in EP:
    for m in ["150", "225"]:
        d = sub[r][m]
        rows.append(f"{lab if m=='150' else ''} & {m} & {pc(d['M4_li'][0])} [{pc(d['M4_li'][1])}, {pc(d['M4_li'][2])}] & "
                    f"{100*d['M4_li'][3]:.0f} & {pc(d['M3_li'][0])} [{pc(d['M3_li'][1])}, {pc(d['M3_li'][2])}] & "
                    f"{pc(d['M4_old'][0])} [{pc(d['M4_old'][1])}, {pc(d['M4_old'][2])}] & "
                    f"{fx(d['rho14'][0])} [{fx(d['rho14'][1])}, {fx(d['rho14'][2])}] \\\\")
T.append(table("tab:subsample", "Results for random subsamples of 150 and 225 of the 300 dwellings (60 subsamples "
               "each): mean and 2.5--97.5 percentiles over subsamples. Share positive: subsamples in which M4 gives "
               "low-income households less strain than M1 (\\%).",
               "@{}llccccc@{}", "Episode & $n$ & M4 vs M1, low inc. (\\%) & Share positive & M3 vs M1, low inc. (\\%) & "
               "M4 vs M1, 65+ (\\%) & $\\rho$(M1,M4)", rows, size="\\footnotesize"))

# ---------------- S14 safety constraint and imperfect knowledge
si = json.load(open(OUT / "rev_safety_imperfect.json")); rows = []
for r, lab in EP:
    for cap in ["0", "6", "12", "24"]:
        s = si["safety"][r][cap]
        if not s["feasible"]:
            rows.append(f"{lab if cap=='0' else ''} & {cap} & \\multicolumn{{7}}{{l}}{{infeasible within the budget}} \\\\"); continue
        rows.append(f"{lab if cap=='0' else ''} & {cap} & {s['SR']['M1']['lowinc']:.1f} & {s['SR']['M4']['lowinc']:.1f} & "
                    f"{s['SR']['M4S']['lowinc']:.1f} & {s['HI']['M1']['all']:.1f} & {s['HI']['M4']['all']:.1f} & "
                    f"{s['HI']['M4S']['all']:.1f} & {s['exceed']['M4S']} \\\\")
T.append(table("tab:safety", "Heat-burden allocation with an indoor safety constraint (M4S): no home may exceed "
               "the stated number of hours with indoor heat index $\\ge$\\SI{39.4}{\\degree C} over the episode, "
               "unless its installed capacity cannot achieve it, in which case it must receive the level that "
               "minimises those hours. Mean heat strain of low-income households (\\si{\\degree C\\,h}), mean "
               "danger hours per home, and number of homes above the cap under M4S (all of them homes whose "
               "capacity cannot meet it). Same budget as the main analysis.",
               "@{}lrrrrrrrr@{}", "Episode & Cap (h) & Strain M1 & Strain M4 & Strain M4S & HI M1 & HI M4 & HI M4S & Above cap",
               rows, size="\\footnotesize"))
rows = []
for k, kl in [("plan_UQ_true_base", "Planned on perturbed curves, evaluated on base curves"),
              ("plan_base_true_UQ", "Planned on base curves, evaluated on perturbed curves")]:
    d = si["imperfect"][k]
    rows.append(f"{kl} & {pc(d['real']['gain']['M4_M1_lowinc'])} & {pc(d['oracle']['gain']['M4_M1_lowinc'])} & "
                f"{pc(d['real']['gain']['M4_M1_age65'])} & {pc(d['oracle']['gain']['M4_M1_age65'])} & "
                + " & ".join(pc(d['E_over_budget'][c], 1) for c in ["M1", "M2", "M3", "M4"]) + " \\\\")
im5 = json.load(open(OUT / "rev_imperfect_5r1c.json")) if (OUT / "rev_imperfect_5r1c.json").exists() else {}
for r, lab in EP:
    if r in im5:
        d = im5[r]
        rows.append(f"Planned on 1R1C, evaluated on five-node model ({lab}) & {pc(d['real']['gain']['M4_M1_lowinc'])} & "
                    f"{pc(d['oracle']['gain']['M4_M1_lowinc'])} & {pc(d['real']['gain']['M4_M1_age65'])} & "
                    f"{pc(d['oracle']['gain']['M4_M1_age65'])} & "
                    + " & ".join(pc(d['E_over_budget'][c], 1) for c in ["M1", "M2", "M3", "M4"]) + " \\\\")
T.append(table("tab:imperfect", "Allocation with imperfect knowledge of dwellings' responses (Houston~A unless "
               "stated). Realised: reduction in mean strain relative to M1 when the allocation computed from one set "
               "of curves is evaluated on another; perfect: when it is computed from the evaluation curves. Energy: "
               "energy actually used relative to the budget (\\%).",
               "@{}p{62mm}rrrrrrrr@{}", "& \\multicolumn{2}{c}{M4, low inc.} & \\multicolumn{2}{c}{M4, 65+} & "
               "\\multicolumn{4}{c}{Energy vs budget (\\%)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-9}\n"
               "Case & Realised & Perfect & Realised & Perfect & M1 & M2 & M3 & M4", rows, size="\\footnotesize"))

(MS / "supp_new.tex").write_text("\n\\clearpage\n".join(T))
print("wrote", len(T), "supplementary tables")
