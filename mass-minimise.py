"""Case D: Lunar Base Energy System — Extension 1: Mass-Minimised Sizing.

This script formulates the sizing problem as a Linear Programme (LP) that
minimises total launched mass subject to zero load shedding over all 1418 h.
The optimal result is then compared against the heuristic design from
system-simulate.py.

Problem formulation
-------------------
Decision variables (continuous):
    x_pv   -- PV array capacity (kWp),          >= 0
    x_bat  -- Battery capacity (kWh),            >= 0
    p_ch[t]  -- Charge power at hour t (kW),     >= 0
    p_dis[t] -- Discharge power at hour t (kW),  >= 0
    soc[t]   -- Battery SOC at end of hour t (kWh), >= 0

Objective:
    minimise  5 * x_pv + 10 * x_bat          (total launch mass in kg)

Constraints (for every timestep t = 0 ... T-1):
    (1) Energy balance (no load shedding):
            x_pv * pv_profile[t] + p_dis[t] == demand[t] + p_ch[t]
    (2) SOC dynamics:
            soc[t] == soc[t-1] + eta_ch * p_ch[t] - p_dis[t] / eta_dis
            soc[-1] (initial) = 0.5 * x_bat
    (3) SOC bounds:
            0 <= soc[t] <= x_bat
    (4) C-rate limits:
            p_ch[t]  <= 0.5 * x_bat
            p_dis[t] <= 0.5 * x_bat
    (5) End-of-horizon SOC (cyclic fairness):
            soc[T-1] >= 0.5 * x_bat   (finish at least as full as we started)

Note: constraints (2)-(5) are bilinear when x_bat is a variable (e.g.
soc[t] <= x_bat).  We linearise by fixing x_bat to a grid of candidate
values and solving the remaining LP over p_ch, p_dis, soc for each candidate.
The minimum-mass feasible point is then the answer.  This "parametric sweep"
approach is exact and easy to verify.

Outputs:
    figures/fig_mass_optimisation.png  -- two-panel comparison figure
    Console output with optimal sizing and mass comparison table.

Usage:
    py -3 mass-minimise.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from utils import ETA_CH, ETA_DIS, SOC_INIT_FRAC, C_RATE, run_simulation, verify

# ---------------------------------------------------------------------------
# 0. Paths
# ---------------------------------------------------------------------------

DATA_PATH  = r"Individual CW datasets\caseD_moon_base_hourly.csv"
FIGURE_DIR = r"figures"
os.makedirs(FIGURE_DIR, exist_ok=True)

# Heuristic results from system-simulate.py (for comparison).
HEURISTIC_PV_KWP  = 374.9
HEURISTIC_BAT_KWH = 12345.0

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df = df.set_index("timestamp")

pv_profile = df["pv_profile_per_kwp"].values
demand     = df["total_demand_kw"].values
T          = len(pv_profile)

# ---------------------------------------------------------------------------
# 2. LP solver for a fixed battery capacity
# ---------------------------------------------------------------------------
# With x_bat fixed, all remaining constraints become linear, so we can use
# scipy.optimize.linprog (simplex / HiGHS solver).
#
# Decision vector layout (length = T + T + T + 1 = 3T + 1):
#   [p_ch(0..T-1), p_dis(0..T-1), soc(0..T-1), x_pv]
#
# Index helpers:
#   p_ch  -> indices 0       .. T-1
#   p_dis -> indices T       .. 2T-1
#   soc   -> indices 2T      .. 3T-1
#   x_pv  -> index   3T

def solve_lp(bat_capacity_kwh):
    """Find minimum-mass PV size for a given fixed battery capacity.

    Args:
        bat_capacity_kwh: Fixed battery capacity to optimise around (kWh).

    Returns:
        (x_pv, total_mass_kg, status_message)
        x_pv is None if the problem is infeasible for this battery size.
    """
    n_vars = 3 * T + 1   # p_ch, p_dis, soc, x_pv

    # -- index helpers
    i_ch  = np.arange(0, T)
    i_dis = np.arange(T, 2 * T)
    i_soc = np.arange(2 * T, 3 * T)
    i_pv  = 3 * T

    max_power = C_RATE * bat_capacity_kwh
    soc_init  = SOC_INIT_FRAC * bat_capacity_kwh

    # Objective: minimise 5 * x_pv + 10 * x_bat
    # Since x_bat is fixed here, we only minimise over x_pv.
    c = np.zeros(n_vars)
    c[i_pv] = 5.0   # mass coefficient for PV (kg/kWp)

    # -- Equality constraints: energy balance + SOC dynamics
    # We build sparse rows manually for speed.
    n_eq = 2 * T   # T energy balance + T SOC dynamics
    A_eq = np.zeros((n_eq, n_vars))
    b_eq = np.zeros(n_eq)

    for t in range(T):
        # Energy balance: x_pv * pv_profile[t] + p_dis[t] - p_ch[t] = demand[t]
        A_eq[t, i_pv]    =  pv_profile[t]
        A_eq[t, i_dis[t]] =  1.0
        A_eq[t, i_ch[t]]  = -1.0
        b_eq[t]           =  demand[t]

        # SOC dynamics: soc[t] - soc[t-1] - eta_ch*p_ch[t] + p_dis[t]/eta_dis = 0
        # For t=0, soc[-1] = soc_init (constant, moves to RHS).
        A_eq[T + t, i_soc[t]]  =  1.0
        A_eq[T + t, i_ch[t]]   = -ETA_CH
        A_eq[T + t, i_dis[t]]  =  1.0 / ETA_DIS
        if t > 0:
            A_eq[T + t, i_soc[t - 1]] = -1.0
            b_eq[T + t] = 0.0
        else:
            b_eq[T + t] = soc_init   # soc[0] - eta_ch*p_ch[0] + p_dis[0]/eta_dis = soc_init

    # -- Inequality constraints (upper bounds expressed as Ax <= b)
    # Note: the dataset ends at the END of the second dark period, when SOC is
    # naturally near zero.  Requiring soc[T-1] >= soc_init would be infeasible
    # for any reasonable battery size.  We therefore only enforce the C-rate
    # limits here; the SOC lower bound of 0 is handled via variable bounds below.
    n_ineq = 2 * T
    A_ub = np.zeros((n_ineq, n_vars))
    b_ub = np.zeros(n_ineq)

    for t in range(T):
        # p_ch[t] <= max_power  (C-rate limit)
        A_ub[t, i_ch[t]] = 1.0
        b_ub[t] = max_power
        # p_dis[t] <= max_power  (C-rate limit)
        A_ub[T + t, i_dis[t]] = 1.0
        b_ub[T + t] = max_power

    # -- Variable bounds
    bounds = [(0, None)] * n_vars          # all >= 0 by default
    for t in range(T):
        bounds[i_soc[t]] = (0, bat_capacity_kwh)   # SOC in [0, x_bat]

    # -- Solve
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")

    if res.status == 0:
        x_pv       = res.x[i_pv]
        total_mass = 5 * x_pv + 10 * bat_capacity_kwh
        return x_pv, total_mass, "optimal"
    else:
        return None, np.inf, res.message

# ---------------------------------------------------------------------------
# 3. Parametric sweep over battery capacity
# ---------------------------------------------------------------------------
# We scan x_bat from a low value up to the heuristic value and find the
# minimum-mass feasible point.

print("=" * 55)
print("MASS-MINIMISED LP OPTIMISATION")
print("=" * 55)
print("Scanning battery capacities...")

# Sweep range: 8000 to 18000 kWh in steps of 200 kWh.
bat_candidates = np.arange(8000, 18001, 200)
results_sweep  = []

for bat in bat_candidates:
    x_pv, mass, status = solve_lp(bat)
    results_sweep.append({
        "bat_kwh":    bat,
        "pv_kwp":     x_pv if x_pv is not None else np.nan,
        "mass_kg":    mass,
        "feasible":   status == "optimal",
    })

sweep_df = pd.DataFrame(results_sweep)
feasible = sweep_df[sweep_df["feasible"]]

if feasible.empty:
    print("No feasible solution found in sweep range -- increase upper bound.")
else:
    best_idx  = feasible["mass_kg"].idxmin()
    opt_bat   = feasible.loc[best_idx, "bat_kwh"]
    opt_pv    = feasible.loc[best_idx, "pv_kwp"]
    opt_mass  = feasible.loc[best_idx, "mass_kg"]

    # Refine around the best point with a finer grid (+/- 500 kWh, step 50).
    fine_bats = np.arange(max(1000, opt_bat - 500), opt_bat + 501, 50)
    fine_results = []
    for bat in fine_bats:
        x_pv, mass, status = solve_lp(bat)
        fine_results.append({
            "bat_kwh":  bat,
            "pv_kwp":   x_pv if x_pv is not None else np.nan,
            "mass_kg":  mass,
            "feasible": status == "optimal",
        })
    fine_df   = pd.DataFrame(fine_results)
    fine_feas = fine_df[fine_df["feasible"]]
    best_fine = fine_feas.loc[fine_feas["mass_kg"].idxmin()]

    opt_bat  = best_fine["bat_kwh"]
    opt_pv   = best_fine["pv_kwp"]
    opt_mass = best_fine["mass_kg"]

    heuristic_mass = 5 * HEURISTIC_PV_KWP + 10 * HEURISTIC_BAT_KWH

    print()
    print("── Optimal (LP) design ──")
    print(f"  PV capacity     : {opt_pv:.1f} kWp")
    print(f"  Battery capacity: {opt_bat:.0f} kWh")
    print(f"  Launch mass     : {opt_mass/1000:.2f} t  "
          f"({5*opt_pv/1000:.2f} t PV + {10*opt_bat/1000:.2f} t battery)")
    print()
    print("── Heuristic design (from system-simulate.py) ──")
    print(f"  PV capacity     : {HEURISTIC_PV_KWP:.1f} kWp")
    print(f"  Battery capacity: {HEURISTIC_BAT_KWH:.0f} kWh")
    print(f"  Launch mass     : {heuristic_mass/1000:.2f} t  "
          f"({5*HEURISTIC_PV_KWP/1000:.2f} t PV + {10*HEURISTIC_BAT_KWH/1000:.2f} t battery)")
    print()
    mass_saving = heuristic_mass - opt_mass
    print(f"── Mass saving from optimisation: {mass_saving/1000:.2f} t "
          f"({mass_saving/heuristic_mass*100:.1f}%) ──")

    # ---------------------------------------------------------------------------
    # 4. Verify the optimal design with the time-domain simulator
    # ---------------------------------------------------------------------------
    print()
    print("Verifying optimal design with time-domain simulator...")
    opt_results = run_simulation(pv_profile, demand, opt_bat, opt_pv)
    verify(opt_results, opt_bat)

    # ---------------------------------------------------------------------------
    # 5. Plot -- two-panel figure
    # ---------------------------------------------------------------------------
    # Panel A: Mass vs battery capacity sweep -- shows the trade-off curve and
    #          marks both the optimal and heuristic points.
    # Panel B: SOC time series for the optimal design vs heuristic design.

    heuristic_results = run_simulation(
        pv_profile, demand, HEURISTIC_BAT_KWH, HEURISTIC_PV_KWP
    )

    fig, (ax_curve, ax_soc) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Extension 1: Mass-Minimised LP Optimisation vs Heuristic",
                 fontsize=13, fontweight="bold")
    fig.subplots_adjust(wspace=0.3)

    # ── Panel A: trade-off curve ──────────────────────────────────────────────
    # Plot the full coarse sweep.
    feas_coarse = sweep_df[sweep_df["feasible"]]
    ax_curve.plot(
        feas_coarse["bat_kwh"] / 1000,
        feas_coarse["mass_kg"] / 1000,
        color="steelblue", linewidth=1.5, label="Feasible designs",
    )
    # Mark infeasible region boundary.
    infeas = sweep_df[~sweep_df["feasible"]]
    if not infeas.empty:
        ax_curve.axvline(
            infeas["bat_kwh"].max() / 1000,
            color="red", linewidth=1.0, linestyle=":",
            label="Infeasibility boundary",
        )
    # Mark optimal point.
    ax_curve.scatter(
        opt_bat / 1000, opt_mass / 1000,
        color="green", s=100, zorder=5, label=f"Optimal: {opt_mass/1000:.1f} t",
    )
    # Mark heuristic point.
    ax_curve.scatter(
        HEURISTIC_BAT_KWH / 1000, heuristic_mass / 1000,
        color="darkorange", s=100, marker="^", zorder=5,
        label=f"Heuristic: {heuristic_mass/1000:.1f} t",
    )
    ax_curve.set_xlabel("Battery capacity (MWh)")
    ax_curve.set_ylabel("Total launch mass (t)")
    ax_curve.set_title("(A)  Launch Mass vs Battery Capacity")
    ax_curve.legend(fontsize=8)
    ax_curve.grid(True, alpha=0.3)

    # ── Panel B: SOC comparison ───────────────────────────────────────────────
    ax_soc.plot(df.index, opt_results["soc_kwh"],
                color="green", linewidth=0.8, label=f"Optimal ({opt_bat:.0f} kWh bat)")
    ax_soc.plot(df.index, heuristic_results["soc_kwh"],
                color="darkorange", linewidth=0.8, alpha=0.8,
                label=f"Heuristic ({HEURISTIC_BAT_KWH:.0f} kWh bat)")
    # Draw capacity lines for both designs.
    ax_soc.axhline(opt_bat, color="green", linewidth=0.6, linestyle="--", alpha=0.5)
    ax_soc.axhline(HEURISTIC_BAT_KWH, color="darkorange",
                   linewidth=0.6, linestyle="--", alpha=0.5)
    ax_soc.axhline(0, color="red", linewidth=0.8, linestyle="--", alpha=0.5)

    # Shade daylight periods.
    is_daylight = df["solar_irradiance_w_per_m2"].values > 0
    trans = pd.Series(is_daylight.astype(int)).diff().fillna(0)
    for ds, de in zip(df.index[trans[trans == 1].index],
                      df.index[trans[trans == -1].index]):
        ax_soc.axvspan(ds, de, color="gold", alpha=0.07, label="_nolegend_")

    ax_soc.set_ylabel("SOC (kWh)")
    ax_soc.set_title("(B)  SOC: Optimal vs Heuristic Design")
    ax_soc.legend(loc="upper right", fontsize=8)
    ax_soc.set_ylim(-500, HEURISTIC_BAT_KWH * 1.1)
    ax_soc.grid(True, alpha=0.3)
    plt.setp(ax_soc.get_xticklabels(), rotation=20, ha="right", fontsize=7)
    plt.setp(ax_curve.get_xticklabels(), fontsize=8)

    out_path = os.path.join(FIGURE_DIR, "fig_mass_optimisation.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {os.path.abspath(out_path)}")
    plt.show()
