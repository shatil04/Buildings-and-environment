"""Figure 8: robustness of the heat-burden currency's advantage, and the
safety-constrained rule's trade-off between strain and indoor danger hours."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "out"
sys.path.insert(0, str(ROOT / "src"))
import analyse2 as B

EP = [("HOU-A", "Houston A"), ("HOU-B", "Houston B"), ("PHX", "Phoenix"), ("CHI", "Chicago")]
COL = {"HOU-A": "#1f4e9c", "HOU-B": "#6a9fd4", "PHX": "#c2571a", "CHI": "#2e8b57"}
MK = {"HOU-A": "o", "HOU-B": "s", "PHX": "D", "CHI": "^"}

def rows():
    sens = json.load(open(OUT / "rev_sensitivity.json")); ac = json.load(open(OUT / "rev_alloc_checks.json"))
    conv = json.load(open(OUT / "rev_convergence.json")); si = json.load(open(OUT / "rev_safety_imperfect.json"))
    im5 = json.load(open(OUT / "rev_imperfect_5r1c.json"))
    g = lambda d: d["gain"]["M4_M1_lowinc"]
    R = [("Main analysis", {e: g(ac[e]["main"]) for e, _ in EP})]
    R.append(("Building parameters perturbed", {"HOU-A": g(B.case(B.load("HOU-A-UQ")))}))
    R.append(("Fan use", {"HOU-A": g(B.case(B.load("HOU-A-FAN"))), "PHX": g(B.case(B.load("PHX-FAN")))}))
    for v, lab in [("5R1C", "Five-node building model"), ("NOCAP", "No indoor humidity limit"),
                   ("LATENT", "Moisture balance, latent loads"), ("STOCK2", "Second stock and linkage draw"),
                   ("LINK1", "Survey linkage redrawn"), ("HH", "Most susceptible adult member"),
                   ("BODY1", "Body characteristics redrawn"), ("CLO50", "Clothing 0.5 clo"), ("MET13", "Activity 1.3 met")]:
        d = {e: g(sens[e][v]) for e, _ in EP if e in sens and v in sens[e]}
        if d: R.append((lab, d))
    R.append(("M4 normaliser: 95th percentile", {e: g(ac[e]["norm"]["p95"]) for e, _ in EP}))
    R.append(("M4 normaliser: fixed 100 °C h", {e: g(ac[e]["norm"]["fixed"]) for e, _ in EP}))
    R.append(("Cost grid 0.1 kWh", {e: g(ac[e]["grid"]["0.1"]) for e, _ in EP}))
    if conv: R.append(("17 cooling levels", {e: g(conv[e]["17"]) for e in conv}))
    R.append(("Costs include spin-up day", {e: g(ac[e]["spin"]) for e, _ in EP}))
    R.append(("Costs as electricity", {e: g(ac[e]["elec"]) for e, _ in EP}))
    R.append(("Planned on perturbed curves", {"HOU-A": g(si["imperfect"]["plan_UQ_true_base"]["real"])}))
    R.append(("Planned on 1R1C, true five-node", {e: g(im5[e]["real"]) for e in im5}))
    return R, si

def draw(path):
    R, si = rows()
    fig = plt.figure(figsize=(6.3, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.36)
    ax = fig.add_subplot(gs[0]); bx = fig.add_subplot(gs[1])
    y = np.arange(len(R))[::-1]
    for yi, (lab, d) in zip(y, R):
        if lab == "Main analysis": ax.axhspan(yi - 0.45, yi + 0.45, color="#eeeeee", zorder=0)
        for k, (e, _) in enumerate(EP):
            if e in d: ax.plot(100 * d[e], yi + (k - 1.5) * 0.13, MK[e], color=COL[e], ms=4.2, mec="white", mew=0.4, zorder=3)
    ax.axvline(0, color="#6B6B6B", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in R]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Low-income strain reduction,\nM4 vs M1 (%; higher = more protective)"); ax.set_xlim(-5, 75)
    ax.set_title("M4 advantage by test", loc="left")
    for e, _ in EP:
        S = si["safety"][e]; caps = ["24", "12", "6", "0"]
        hi = [S["6"]["HI"]["M4"]["all"]] + [S[c]["HI"]["M4S"]["all"] for c in caps]
        sr = [S["6"]["SR"]["M4"]["lowinc"]] + [S[c]["SR"]["M4S"]["lowinc"] for c in caps]
        bx.plot(hi, sr, "-", color=COL[e], lw=1.1, zorder=2)
        bx.plot(hi[0], sr[0], MK[e], color=COL[e], ms=5.5, mec="white", mew=0.5, zorder=3)
        bx.plot(hi[1:], sr[1:], MK[e], color=COL[e], ms=3.6, mfc="white", mew=0.9, zorder=3)
        bx.plot(S["6"]["HI"]["M1"]["all"], S["6"]["SR"]["M1"]["lowinc"], MK[e], color=COL[e], ms=6, mfc="none", mew=1.3, zorder=3)
    bx.set_xlabel("Danger-range heat-index\nhours per home"); bx.set_ylabel("Low-income strain (°C h)")
    bx.set_title("Capping indoor danger hours", loc="left"); bx.margins(0.06)
    h = [Line2D([], [], marker=MK[e], color=COL[e], ls="", ms=5, label=l) for e, l in EP]
    h += [Line2D([], [], marker="o", color="#444", ls="", ms=5, label="M4, no cap"),
          Line2D([], [], marker="o", color="#444", mfc="white", ls="", ms=4, label="M4, cap 24→0 h (right to left)"),
          Line2D([], [], marker="o", color="#444", mfc="none", ls="", ms=5, label="M1 energy share")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    return fig, ax, bx

if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
    fig, ax, bx = draw(OUT / "fig_robust.pdf")
    ax.text(-0.95, 1.02, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)
    bx.text(-0.18, 1.02, "b", transform=bx.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(OUT / "fig_robust.pdf"); print("wrote fig_robust.pdf")
