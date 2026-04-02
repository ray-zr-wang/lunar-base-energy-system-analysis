"""Export individual report figures from simulation results.

This script re-runs all necessary simulations and saves four cropped
figures named by their report location:

    sec4_fig1.png  -- Section 4 Verification: SOC time series + charge/discharge power
    sec5_fig2.png  -- Section 5.1 Results: PV generation vs demand
    sec5_fig3.png  -- Section 5.2 Extension 1: mass trade-off curve (LP sweep)
    sec5_fig4.png  -- Section 5.3 Extension 2: SOC redundancy comparison

Original full-panel figures in figures/ are not modified.
Report figures are saved to figures/report/.

Note: the LP parametric sweep (Fig. 3) takes ~2-3 minutes to run.

Usage:
    py -3 export_report_figures.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.optimize import linprog

from utils import ETA_CH, ETA_DIS, SOC_INIT_FRAC, C_RATE, run_simulation

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH  = r"Individual CW datasets\caseD_moon_base_hourly.csv"
OUT_DIR    = r"figures\report"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Known design parameters (from previous runs) ──────────────────────────────
HEURISTIC_PV_KWP  = 374.9
HEURISTIC_BAT_KWH = 12345.0
OPTIMAL_PV_KWP    = 730.4
OPTIMAL_BAT_KWH   = 11600.0
REDUNDANT_BAT_KWH = 11700.0

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df = df.set_index("timestamp")

pv_profile = df["pv_profile_per_kwp"].values
demand     = df["total_demand_kw"].values
T          = len(pv_profile)

# Daylight mask for shading
is_daylight = df["solar_irradiance_w_per_m2"].values > 0
trans       = pd.Series(is_daylight.astype(int)).diff().fillna(0)
d_starts    = df.index[trans[trans == 1].index]
d_ends      = df.index[trans[trans == -1].index]

def shade(ax, alpha=0.09):
    """Shade daylight periods gold."""
    for ds, de in zip(d_starts, d_ends):
        ax.axvspan(ds, de, color="gold", alpha=alpha, label="_nolegend_")

# Shared matplotlib style
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        9,
    "axes.titlesize":   9,
    "axes.labelsize":   9,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
    "legend.fontsize":  8,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "figure.dpi":       150,
})

print("Running simulations...")
res_heuristic = run_simulation(pv_profile, demand, HEURISTIC_BAT_KWH, HEURISTIC_PV_KWP)
res_optimal   = run_simulation(pv_profile, demand, OPTIMAL_BAT_KWH,   OPTIMAL_PV_KWP)
res_redundant = run_simulation(pv_profile, demand, REDUNDANT_BAT_KWH, OPTIMAL_PV_KWP * 0.8)
res_opt_deg   = run_simulation(pv_profile, demand, OPTIMAL_BAT_KWH,   OPTIMAL_PV_KWP * 0.8)
print("Simulations done.")

# ─────────────────────────────────────────────────────────────────────────────
# sec4_fig1.png
# Section 4 Verification — SOC time series (top) + charge/discharge power (bottom)
# ─────────────────────────────────────────────────────────────────────────────

fig, (ax_soc, ax_pwr) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
fig.subplots_adjust(hspace=0.35)

# -- Top: SOC
ax_soc.plot(df.index, res_heuristic["soc_kwh"],
            color="steelblue", linewidth=0.9, label="SOC")
ax_soc.axhline(HEURISTIC_BAT_KWH, color="green", linewidth=0.8,
               linestyle="--", label="100% capacity")
ax_soc.axhline(0, color="red", linewidth=0.8,
               linestyle="--", label="0% (empty)")
shade(ax_soc)
ax_soc.set_ylabel("SOC (kWh)")
ax_soc.set_title("(a)  Battery State of Charge — Heuristic Design")
ax_soc.legend(loc="upper right")
ax_soc.set_ylim(-300, HEURISTIC_BAT_KWH * 1.08)
ax_soc.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

# -- Bottom: charge / discharge power
ax_pwr.fill_between(df.index,  res_heuristic["charge_kw"],
                    color="green", alpha=0.6, label="Charging")
ax_pwr.fill_between(df.index, -res_heuristic["discharge_kw"],
                    color="tomato", alpha=0.6, label="Discharging")
ax_pwr.axhline(0, color="black", linewidth=0.5)
shade(ax_pwr)
ax_pwr.set_ylabel("Power (kW)")
ax_pwr.set_title("(b)  Battery Charge / Discharge Power")
ax_pwr.legend(loc="upper right")
plt.setp(ax_pwr.get_xticklabels(), rotation=15, ha="right")

fig.savefig(os.path.join(OUT_DIR, "sec4_fig1.png"),
            dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: sec4_fig1.png")

# ─────────────────────────────────────────────────────────────────────────────
# sec5_fig2.png
# Section 5.1 Results — PV generation vs total demand
# ─────────────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 3.2))

ax.fill_between(df.index, res_heuristic["pv_gen_kw"],
                alpha=0.55, color="gold", label="PV generation")
ax.plot(df.index, res_heuristic["demand_kw"],
        color="navy", linewidth=0.9, label="Total demand")
shade(ax)
ax.set_ylabel("Power (kW)")
ax.set_title("PV Generation vs Total Demand — Heuristic Design (1,418 h)")
ax.legend(loc="upper right")
ax.set_ylim(0)
plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "sec5_fig2.png"),
            dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: sec5_fig2.png")

# ─────────────────────────────────────────────────────────────────────────────
# sec5_fig3.png
# Section 5.2 Extension 1 — Mass trade-off curve from LP parametric sweep
# ─────────────────────────────────────────────────────────────────────────────

print("Running LP parametric sweep for Fig. 3 (this takes ~2 min)...")

def solve_lp_mass(bat_capacity_kwh):
    """Return (x_pv, total_mass_kg) for a fixed battery capacity, or None."""
    max_power = C_RATE * bat_capacity_kwh
    soc_init  = SOC_INIT_FRAC * bat_capacity_kwh
    n_vars    = 3 * T + 1

    i_ch  = np.arange(0, T)
    i_dis = np.arange(T, 2 * T)
    i_soc = np.arange(2 * T, 3 * T)
    i_pv  = 3 * T

    c = np.zeros(n_vars)
    c[i_pv] = 5.0

    A_eq = np.zeros((2 * T, n_vars))
    b_eq = np.zeros(2 * T)
    for t in range(T):
        A_eq[t, i_pv]      =  pv_profile[t]
        A_eq[t, i_dis[t]]  =  1.0
        A_eq[t, i_ch[t]]   = -1.0
        b_eq[t]             =  demand[t]
        A_eq[T+t, i_soc[t]] =  1.0
        A_eq[T+t, i_ch[t]]  = -ETA_CH
        A_eq[T+t, i_dis[t]] =  1.0 / ETA_DIS
        if t > 0:
            A_eq[T+t, i_soc[t-1]] = -1.0
        else:
            b_eq[T+t] = soc_init

    A_ub = np.zeros((2 * T, n_vars))
    b_ub = np.zeros(2 * T)
    for t in range(T):
        A_ub[t,   i_ch[t]]  = 1.0; b_ub[t]   = max_power
        A_ub[T+t, i_dis[t]] = 1.0; b_ub[T+t] = max_power

    bounds = [(0, None)] * n_vars
    for t in range(T):
        bounds[i_soc[t]] = (0, bat_capacity_kwh)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if res.status == 0:
        x_pv = res.x[i_pv]
        return x_pv, 5 * x_pv + 10 * bat_capacity_kwh
    return None, np.inf

bat_range  = np.arange(8000, 18001, 200)
masses     = []
feasible   = []

for bat in bat_range:
    _, mass = solve_lp_mass(bat)
    if np.isfinite(mass):
        masses.append(mass)
        feasible.append(bat)

feasible = np.array(feasible)
masses   = np.array(masses)

# Find minimum
best_idx  = np.argmin(masses)
opt_bat   = feasible[best_idx]
opt_mass  = masses[best_idx]

heuristic_mass = 5 * HEURISTIC_PV_KWP + 10 * HEURISTIC_BAT_KWH

print(f"  LP optimal: bat={opt_bat:.0f} kWh, mass={opt_mass/1000:.2f} t")

fig, ax = plt.subplots(figsize=(6, 3.8))

ax.plot(feasible / 1000, masses / 1000,
        color="steelblue", linewidth=1.8, label="Feasible designs")

# Infeasibility boundary
if len(bat_range) > len(feasible):
    boundary = bat_range[np.searchsorted(bat_range, feasible[0])] / 1000
    ax.axvline(boundary, color="red", linewidth=1.0, linestyle=":",
               label="Infeasibility boundary")

# Mark optimal
ax.scatter(opt_bat / 1000, opt_mass / 1000,
           color="green", s=90, zorder=6,
           label=f"LP optimal: {opt_mass/1000:.1f} t")

# Mark heuristic
ax.scatter(HEURISTIC_BAT_KWH / 1000, heuristic_mass / 1000,
           color="darkorange", s=90, marker="^", zorder=6,
           label=f"Heuristic: {heuristic_mass/1000:.1f} t")

# Annotate saving
ax.annotate(f"Saving: {(heuristic_mass-opt_mass)/1000:.1f} t",
            xy=((opt_bat/1000 + HEURISTIC_BAT_KWH/1000) / 2,
                (opt_mass/1000 + heuristic_mass/1000) / 2),
            fontsize=8, ha="center",
            arrowprops=None, color="grey")

ax.set_xlabel("Battery capacity (MWh)")
ax.set_ylabel("Total launched mass (t)")
ax.set_title("Launch Mass vs Battery Capacity — LP Parametric Sweep")
ax.legend(loc="upper left")

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "sec5_fig3.png"),
            dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: sec5_fig3.png")

# ─────────────────────────────────────────────────────────────────────────────
# sec5_fig4.png
# Section 5.3 Extension 2 — SOC comparison: normal vs 80% PV vs redundant
# ─────────────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 3.5))

ax.plot(df.index, res_optimal["soc_kwh"],
        color="green", linewidth=0.9, label="100% PV — normal operation")
ax.plot(df.index, res_opt_deg["soc_kwh"],
        color="tomato", linewidth=0.9, linestyle="--",
        label=f"80% PV — original battery ({OPTIMAL_BAT_KWH:.0f} kWh)")
ax.plot(df.index, res_redundant["soc_kwh"],
        color="purple", linewidth=0.9, linestyle="-.",
        label=f"80% PV — +100 kWh battery ({REDUNDANT_BAT_KWH:.0f} kWh)")

ax.axhline(OPTIMAL_BAT_KWH, color="grey", linewidth=0.6,
           linestyle=":", label="_nolegend_")
ax.axhline(0, color="red", linewidth=0.7, linestyle="--", alpha=0.5)
shade(ax)

# Annotate the load shedding event
shed_mask = res_opt_deg["load_shed_kw"] > 0
if shed_mask.any():
    shed_time = df.index[shed_mask][0]
    ax.annotate("83 kWh shed\n(end of 2nd dark period)",
                xy=(shed_time, 200),
                xytext=(shed_time - pd.Timedelta(days=18), 7000),
                arrowprops=dict(arrowstyle="->", color="tomato"),
                fontsize=7.5, color="tomato", ha="center")

ax.set_ylabel("SOC (kWh)")
ax.set_title("Battery SOC — LP Optimal Design: Normal vs 80% PV vs Redundant")
ax.legend(loc="upper right")
ax.set_ylim(-300, OPTIMAL_BAT_KWH * 1.1)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "sec5_fig4.png"),
            dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: sec5_fig4.png")

# ─────────────────────────────────────────────────────────────────────────────
print()
print("All report figures saved to:", os.path.abspath(OUT_DIR))
print()
print("Insert into report:")
print("  sec4_fig1.png  ->  Section 4 [INSERT Fig. 1]")
print("  sec5_fig2.png  ->  Section 5.1 [INSERT Fig. 2]")
print("  sec5_fig3.png  ->  Section 5.2 [INSERT Fig. 3]")
print("  sec5_fig4.png  ->  Section 5.3 [INSERT Fig. 4]")
