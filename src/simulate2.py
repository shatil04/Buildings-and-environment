"""
Stage 3 (extended). Coupled dwelling and occupant simulation with options used
for the sensitivity and convergence analyses.

Building model
  1r1c   single-node model of the main analysis (exact hourly integration)
  5r1c   ISO 13790 / ISO 52016-1 type hourly model with air, surface and mass
         nodes; the occupant sees air temperature and, as mean radiant
         temperature, the surface-node temperature
Indoor humidity
  cap60  indoor vapour pressure follows outdoor air; capped at 60 % RH while an
         air conditioner runs (main analysis)
  nocap  indoor vapour pressure always equals outdoor
  latent hourly moisture balance: infiltration, occupant and household moisture
         gains, latent removal by vapour-compression units at a sensible heat
         ratio of 0.75 (floor: coil saturation at 12 C), moisture added by
         evaporative coolers
Occupant
  clo, met  clothing insulation and activity (main analysis 0.35 clo, 1.1 met)
  body      seed for redrawing height, body mass and body fat (0 = as sampled)
  fan       electric fan (0.8 m/s) above 26 C indoor air temperature

Each occupant's usual core temperature is computed in the same run, at steady
state in their own home (air and radiant temperature at their setpoint, 60 % RH,
same clothing and activity), so that strain is always measured against a
baseline that matches the run.

    python src/simulate2.py --run HOU-A --city HOU --levels 33 --tag L33
"""
import argparse, json, re, time, warnings
import numpy as np
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SPIN, HOURS, SUB = 24, 96, 1200.0
PER_H = int(3600 / SUB)
R_IP2SI = 0.1761
P_ATM = 101325.0

def psat(t): return 610.94 * np.exp(17.625 * t / (t + 243.04))
def w_from_vp(vp): return 0.622 * vp / (P_ATM - vp)
def vp_from_w(w): return w * P_ATM / (0.622 + w)

def heat_index_c(t, rh):
    f = t * 9 / 5 + 32
    hi = 0.5 * (f + 61.0 + (f - 68.0) * 1.2 + rh * 0.094)
    full = (-42.379 + 2.04901523 * f + 10.14333127 * rh - 0.22475541 * f * rh
            - 6.83783e-3 * f * f - 5.481717e-2 * rh * rh + 1.22874e-3 * f * f * rh
            + 8.5282e-4 * f * rh * rh - 1.99e-6 * f * f * rh * rh)
    use = (hi + f) / 2 >= 80
    hi = np.where(use, full, hi)
    adj1 = np.where((rh < 13) & (f >= 80) & (f <= 112),
                    -((13 - rh) / 4) * np.sqrt(np.clip((17 - np.abs(f - 95)) / 17, 0, None)), 0)
    adj2 = np.where((rh > 85) & (f >= 80) & (f <= 87), ((rh - 85) / 10) * ((87 - f) / 5), 0)
    hi = hi + np.where(use, adj1 + adj2, 0)
    return (hi - 32) * 5 / 9

# ------------------------------------------------------------ geometry
def _rval(s):
    m = re.search(r"R-(\d+)", s); return float(m.group(1)) if m else 0.0
def _ach50(s):
    m = re.search(r"(\d+)\s*ACH50", s); return float(m.group(1)) if m else 15.0
def _sqft(s):
    n = [float(x) for x in re.findall(r"\d+", s.replace("+", ""))]
    if not n: return 1500.0
    return n[0] * (1.25 if "+" in s else 1.0) if len(n) == 1 else float(np.mean(n))
def _stories(s):
    m = re.match(r"(\d+)", s); return float(m.group(1)) if m else 1.0
def _winq(s):
    if s == "Void": return 0.0
    return ({"Single": 0., "Double": 1., "Triple": 2.}[s.split(",")[0].strip()]
            + ("Low-E" in s) + ("Non-metal" in s) + 0.5 * ("Storm" in s))
def _wwr(s):
    n = [float(x) for x in re.findall(r"\d+", s)]; return (np.mean(n) / 100.0) if n else 0.15

def geometry(meta):
    """Component areas and conductances, reproducing build_stock.py exactly."""
    out = []
    for r in meta:
        A_f = _sqft(r["Geometry Floor Area"]) * 0.0929
        mf = r["Geometry Building Type RECS"].startswith("Multi-Family")
        st = 1.0 if mf else _stories(r["Geometry Stories"]); foot = A_f / st
        A_wall = 4 * np.sqrt(max(foot, 20.0)) * 2.7 * st * (0.5 if mf else 1.0)
        A_win = _wwr(r["Window Areas"]) * A_wall
        U_wall = 1.0 / max((_rval(r["Insulation Wall"]) + 5.0) * R_IP2SI, 0.10)
        U_ceil = 1.0 / max((_rval(r["Insulation Ceiling"]) + 4.0) * R_IP2SI, 0.10)
        wq = _winq(r["Windows"]); U_win = max(5.9 - 1.4 * wq, 1.4)
        A_ceil = foot * 0.35 if mf else foot
        ach = _ach50(r["Infiltration"]) / 17.0
        H_ve = ach * A_f * 2.7 * 1200.0 / 3600.0
        out.append(dict(A_f=A_f, H_op=U_wall * (A_wall - A_win) + U_ceil * A_ceil,
                        H_w=U_win * A_win, H_ve=H_ve, U_ceil=U_ceil, A_ceil=A_ceil, ach=ach,
                        V=A_f * 2.7, ctype=r["HVAC Cooling Type"]))
    return out

# ------------------------------------------------------------ dwelling models
def dwelling_1r1c(i, frac, F, P, Gm):
    UA, C = P["UA"][i], P["Cap"][i]; Tset = P["Tset"][i]; qmax = P["Qmax"][i] * frac
    T_out, I_sol = F["T_out"], F["I_sol"]
    a = np.exp(-UA * 3600.0 / C)
    T = T_out[0] + 1.0; Tin = np.zeros(HOURS); q = np.zeros(HOURS)
    for k in range(HOURS):
        G = P["Asol"][i] * I_sol[k] * 0.35 + P["Qint"][i]
        T_free = T_out[k] + G / UA + (T - T_out[k] - G / UA) * a
        q_need = (T_free - Tset) * UA / (1.0 - a)
        qc = min(max(q_need, 0.0), qmax)
        T = T_free - qc * (1.0 - a) / UA
        Tin[k] = T; q[k] = qc
    return Tin, Tin.copy(), q

def dwelling_5r1c(i, frac, F, P, Gm):
    """ISO 13790 Annex C hourly 5R1C model; cooling on air temperature with ideal
    thermostat limited by capacity."""
    g = Gm[i]; A_f = g["A_f"]; Tset = P["Tset"][i]; qmax = P["Qmax"][i] * frac
    T_out, I_sol = F["T_out"], F["I_sol"]
    A_m, A_t = 2.5 * A_f, 4.5 * A_f
    H_is, H_ms, H_w, H_ve = 3.45 * A_t, 9.1 * A_m, g["H_w"], g["H_ve"]
    H_em = 1.0 / max(1.0 / g["H_op"] - 1.0 / H_ms, 1e-6)
    Cm = P["Cap"][i]
    H1 = 1.0 / (1.0 / H_ve + 1.0 / H_is); H2 = H1 + H_w; H3 = 1.0 / (1.0 / H2 + 1.0 / H_ms)
    th_m = T_out[0] + 1.0
    Tin = np.zeros(HOURS); Ts = np.zeros(HOURS); q = np.zeros(HOURS)
    for k in range(HOURS):
        te = T_out[k]
        Phi_int = P["Qint"][i]; Phi_sol = P["Asol"][i] * I_sol[k] * 0.35
        Phi_roof = g["U_ceil"] * g["A_ceil"] * 0.04 * 0.6 * I_sol[k]   # sol-air excess, roof
        Phi_ia = 0.5 * Phi_int
        Phi_m = A_m / A_t * (0.5 * Phi_int + Phi_sol) + Phi_roof
        Phi_st = (1 - A_m / A_t - H_w / (9.1 * A_t)) * (0.5 * Phi_int + Phi_sol)
        def step(phc):
            Phi_mtot = Phi_m + H_em * te + H3 * (Phi_st + H_w * te + H1 * ((Phi_ia + phc) / H_ve + te)) / H2
            mt = (th_m * (Cm / 3600 - 0.5 * (H3 + H_em)) + Phi_mtot) / (Cm / 3600 + 0.5 * (H3 + H_em))
            tm = 0.5 * (mt + th_m)
            ts = (H_ms * tm + Phi_st + H_w * te + H1 * (te + (Phi_ia + phc) / H_ve)) / (H_ms + H_w + H1)
            ta = (H_is * ts + H_ve * te + Phi_ia + phc) / (H_is + H_ve)
            return ta, ts, mt
        a0, s0, m0 = step(0.0)
        phc = 0.0
        if a0 > Tset and qmax > 0:
            p10 = -10.0 * A_f
            a10, _, _ = step(p10)
            need = p10 * (Tset - a0) / (a10 - a0)
            phc = max(need, -qmax)
            a0, s0, m0 = step(phc)
        th_m = m0; Tin[k] = a0; Ts[k] = s0; q[k] = -phc
    return Tin, Ts, q

def humidity(mode, i, F, P, Gm, Tin, q):
    T_out, RH_out = F["T_out"], F["RH_out"]
    vp_out = RH_out / 100.0 * psat(T_out); on = q > 0
    if mode == "cap60":
        vp = np.where(on, np.minimum(vp_out, 0.60 * psat(Tin)), vp_out)
    elif mode == "nocap":
        vp = vp_out
    else:  # latent moisture balance
        g = Gm[i]; M = 1.2 * g["V"]; m_inf = 1.2 * g["V"] * g["ach"] / 3600.0
        gen = (0.10 + 0.05 * int(P["hhsize"][i])) / 3600.0          # kg/s
        w_out = w_from_vp(vp_out); w = w_out[0]; wfloor = w_from_vp(psat(12.0))
        evap = g["ctype"] == "Evaporative or Swamp Cooler"
        vp = np.zeros(HOURS)
        for k in range(HOURS):
            if evap and on[k]:
                w = w_out[k] + 0.0033 * min(q[k] / max(P["Qmax"][i], 1.0), 1.0) * 1.0
            else:
                lat = q[k] * (1 - 0.75) / 0.75 / 2.45e6 if on[k] else 0.0   # kg/s removed
                weq = w_out[k] + (gen - lat) / m_inf
                a = np.exp(-m_inf * 3600.0 / M)
                w = weq + (w - weq) * a
                if on[k]: w = max(w, min(wfloor, w_out[k]))
            vp[k] = vp_from_w(w)
    return np.clip(100.0 * vp / psat(Tin), 5, 98)

# ------------------------------------------------------------ occupant
G = {}
def init(cfg):
    from pythermalcomfort.models import JOS3
    import jos3 as upstream
    city = cfg["city"]
    F = dict(np.load(ROOT / "work" / f"forcing_{cfg['episode']}.npz"))
    P = dict(np.load(ROOT / "work" / f"stock_{city}.npz", allow_pickle=True))
    meta = json.load(open(ROOT / "work" / f"stock_{city}_meta.json"))
    if cfg.get("stockfile"):
        P = dict(np.load(ROOT / "work" / cfg["stockfile"], allow_pickle=True))
    if cfg["body"]:
        r = np.random.default_rng(1000 + cfg["body"]); n = len(P["UA"]); sex = P["sex"]
        P["height"] = np.where(sex == "male", 1.75, 1.62) + r.normal(0, 0.06, n)
        P["weight"] = np.where(sex == "male", 86, 74) + r.normal(0, 12, n)
        P["fat"] = np.clip(np.where(sex == "male", 24, 34) + r.normal(0, 4, n), 10, 45)
    G.update(F=F, P=P, Gm=geometry(meta), cfg=cfg, JOS3=JOS3, up=upstream.JOS3,
             TB=np.array(JOS3().t_body, float).copy())

def make_person(i, P):
    kw = dict(height=float(P["height"][i]), weight=float(max(P["weight"][i], 35.0)),
              fat=float(P["fat"][i]), age=int(P["age"][i]), sex=str(P["sex"][i]))
    m = G["JOS3"](**kw)
    sp = float(np.mean(m.cr_set_point)); fixed = False
    if (not np.isfinite(sp)) or sp < 35.5:
        u = G["up"](**kw)
        m.cr_set_point = np.array(u.setpt_cr, float).copy()
        m.sk_set_point = np.array(u.setpt_sk, float).copy()
        m.t_body = G["TB"].copy(); fixed = True
    m.clo, m.par = G["cfg"]["clo"], G["cfg"]["met"]
    return m, fixed

def baseline(i, P):
    m, _ = make_person(i, P)
    m.v, m.to, m.rh = 0.15, float(P["Tset"][i]), 60.0
    c = []
    for k in range(48):
        m.simulate(times=PER_H, dtime=SUB, output=False)
        if k >= 24: c.append(float(m.t_core[2]))
    return float(np.mean(c))

def occupant(i, Tin, Trad, rh_in, P):
    m, fixed = make_person(i, P)
    core = np.zeros(HOURS); wl = np.zeros(HOURS)
    for k in range(HOURS):
        m.tdb = float(Tin[k]); m.tr = float(Trad[k]); m.rh = float(rh_in[k])
        m.v = 0.8 if (G["cfg"]["fan"] and Tin[k] > 26.0) else 0.15
        m.simulate(times=PER_H, dtime=SUB, output=True)
        d = m.dict_results()
        core[k] = float(m.t_core[2])
        wl[k] = float(np.asarray(d["weight_loss_by_evap_and_res"][-PER_H:], float).mean()) * 3600.0
        m._history = []
    return core, wl, fixed

def job(i):
    F, P, Gm, cfg = G["F"], G["P"], G["Gm"], G["cfg"]
    LV = np.linspace(0.0, 1.0, cfg["levels"]); L = len(LV)
    model = dwelling_5r1c if cfg["model"] == "5r1c" else dwelling_1r1c
    keys = ["E", "ESPIN", "DH", "S37", "S38", "H38", "PK", "SW", "HI", "TMAX"]
    out = {k: np.zeros(L) for k in keys}
    traj = {k: np.zeros((L, HOURS - SPIN), np.float32) for k in ["core", "tin", "trad", "rh", "q"]}
    b = baseline(i, P); fixed = False
    for j, f in enumerate(LV):
        Tin, Trad, q = model(i, f, F, P, Gm)
        if cfg["model"] == "1r1c" and cfg["mrt"] == "air": Trad = Tin
        rh_in = humidity(cfg["rh"], i, F, P, Gm, Tin, q)
        core, wl, fixed = occupant(i, Tin, Trad, rh_in, P)
        c, t, h = core[SPIN:], Tin[SPIN:], heat_index_c(Tin[SPIN:], rh_in[SPIN:])
        out["E"][j] = q[SPIN:].sum() / 1000.0
        out["ESPIN"][j] = q[:SPIN].sum() / 1000.0
        out["DH"][j] = np.clip(t - 26.0, 0, None).sum()
        out["S37"][j] = np.clip(c - 37.0, 0, None).sum()
        out["S38"][j] = np.clip(c - 38.0, 0, None).sum()
        out["H38"][j] = float((c >= 38.0).sum())
        out["PK"][j] = c.max()
        out["SW"][j] = 100.0 * wl[SPIN:].sum() / 1000.0 / max(P["weight"][i], 35.0) / 3.0
        out["HI"][j] = float((h >= 39.4).sum())
        out["TMAX"][j] = t.max()
        traj["core"][j] = c; traj["tin"][j] = t; traj["trad"][j] = Trad[SPIN:]
        traj["rh"][j] = rh_in[SPIN:]; traj["q"][j] = q[SPIN:] / 1000.0
    return i, out, traj, fixed, b

def run(cfg, workers=2, limit=0):
    city = cfg["city"]
    P = np.load(ROOT / "work" / (cfg.get("stockfile") or f"stock_{city}.npz"), allow_pickle=True)
    n = limit or len(P["UA"])
    t0 = time.time()
    with Pool(workers, initializer=init, initargs=(cfg,)) as pool:
        res = pool.map(job, range(n), chunksize=2)
    res.sort(key=lambda x: x[0])
    arrs = {k: np.vstack([r[1][k] for r in res]) for k in res[0][1]}
    tr = {k: np.stack([r[2][k] for r in res]) for k in res[0][2]}
    fix = np.array([r[3] for r in res]); base = np.array([r[4] for r in res])
    np.savez_compressed(ROOT / "work" / f"curves_{cfg['name']}.npz",
                        LEVELS=np.linspace(0, 1, cfg["levels"]), d=P["dep"][:n], age=P["age"][:n],
                        FIX=fix, base_core=base, cfg=json.dumps(cfg), **arrs, **tr)
    print(f"{cfg['name']}: n={n} {time.time()-t0:.0f}s demand {arrs['E'][:, -1].sum():.0f} kWh", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--episode", required=True)
    ap.add_argument("--city", required=True); ap.add_argument("--levels", type=int, default=9)
    ap.add_argument("--model", default="1r1c"); ap.add_argument("--mrt", default="air")
    ap.add_argument("--rh", default="cap60"); ap.add_argument("--clo", type=float, default=0.35)
    ap.add_argument("--met", type=float, default=1.1); ap.add_argument("--body", type=int, default=0)
    ap.add_argument("--fan", action="store_true"); ap.add_argument("--stockfile", default="")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in ["name", "episode", "city", "levels", "model", "mrt", "rh",
                                      "clo", "met", "body", "fan", "stockfile"]}
    run(cfg, a.workers, a.limit)
