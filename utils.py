"""Case D: Lunar Base Energy System — Shared utility functions.

This module contains the core simulation and verification logic that is
reused by system-simulate.py, mass-minimise.py, and redundancy-analysis.py.
Keeping it here means we only need to maintain one copy of the physics.

Main functions:
    run_simulation  -- hour-by-hour dispatch loop, returns results as a DataFrame
    verify          -- checks energy balance and SOC bounds, prints a report
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# System parameters (from CW spec -- do not change these)
# ---------------------------------------------------------------------------

ETA_CH  = 0.95   # charge efficiency
ETA_DIS = 0.95   # discharge efficiency
C_RATE  = 0.5    # max charge/discharge power = C_RATE * battery capacity (kW per kWh)
SOC_MIN = 0.0    # minimum allowed SOC as a fraction of capacity (0 = fully empty)
SOC_MAX = 1.0    # maximum allowed SOC as a fraction of capacity (1 = fully full)
SOC_INIT_FRAC = 0.5  # starting SOC = 50% of capacity


# ---------------------------------------------------------------------------
# Core simulation function
# ---------------------------------------------------------------------------

def run_simulation(pv_profile, demand, bat_capacity_kwh, pv_capacity_kwp):
    """Run an hour-by-hour greedy dispatch simulation for the lunar base.

    The dispatch policy is simple and greedy:
      1. PV generates power proportional to the installed capacity.
      2. Any surplus PV (after meeting demand) charges the battery.
      3. If PV alone can't meet demand, the battery discharges to cover the gap.
      4. If neither PV nor battery can cover demand, the remainder is load-shed.

    At every step we respect the battery's SOC bounds and C-rate limits.

    Args:
        pv_profile:        Array of pv_profile_per_kwp values (kWh/h per kWp),
                           length = number of timesteps.
        demand:            Array of total demand values (kW = kWh/h), same length.
        bat_capacity_kwh:  Usable battery capacity (kWh).
        pv_capacity_kwp:   Installed PV array size (kWp).

    Returns:
        A pandas DataFrame with one row per timestep and these columns:
            pv_gen_kw       -- actual PV generation (kW)
            demand_kw       -- load demand (kW)
            charge_kw       -- power going into the battery (kW)
            discharge_kw    -- power coming out of the battery (kW)
            soc_kwh         -- battery state of charge at END of timestep (kWh)
            load_shed_kw    -- unmet demand (kW); design goal is zero
    """
    n = len(pv_profile)

    # Pre-allocate result arrays for speed -- much faster than appending to lists.
    pv_gen      = np.zeros(n)
    charge      = np.zeros(n)
    discharge   = np.zeros(n)
    soc         = np.zeros(n)
    load_shed   = np.zeros(n)
    curtail     = np.zeros(n)   # PV that can't be stored or used (battery full)

    # Max charge/discharge power is limited by the C-rate constraint.
    max_power_kw = C_RATE * bat_capacity_kwh

    # Battery starts at 50% capacity.
    soc_current = SOC_INIT_FRAC * bat_capacity_kwh

    for t in range(n):
        # -- Step 1: calculate how much PV is available this hour.
        pv_gen[t] = pv_capacity_kwp * pv_profile[t]

        # -- Step 2: work out the net power balance.
        #    Positive net = surplus (PV > demand) -> charge battery.
        #    Negative net = deficit (PV < demand) -> discharge battery.
        net = pv_gen[t] - demand[t]

        if net >= 0:
            # Surplus PV -- try to charge the battery.
            # Can't exceed C-rate limit or overfill the battery.
            headroom = (SOC_MAX * bat_capacity_kwh - soc_current) / ETA_CH
            charge[t] = min(net, max_power_kw, headroom)
            soc_current += charge[t] * ETA_CH
            # Any surplus that couldn't be stored is curtailed (wasted).
            curtail[t] = net - charge[t]

        else:
            # Deficit -- try to discharge the battery to cover the gap.
            # Can't exceed C-rate limit or drain below SOC_MIN.
            gap = -net   # positive value of the shortfall
            available = (soc_current - SOC_MIN * bat_capacity_kwh) * ETA_DIS
            discharge[t] = min(gap, max_power_kw, available)
            soc_current -= discharge[t] / ETA_DIS

            # If the battery couldn't cover everything, the rest is load-shed.
            load_shed[t] = max(0.0, gap - discharge[t])

        soc[t] = soc_current

    results = pd.DataFrame({
        "pv_gen_kw":    pv_gen,
        "demand_kw":    demand,
        "charge_kw":    charge,
        "discharge_kw": discharge,
        "soc_kwh":      soc,
        "load_shed_kw": load_shed,
        "curtail_kw":   curtail,   # excess PV wasted when battery is full
    })
    return results


# ---------------------------------------------------------------------------
# Verification function
# ---------------------------------------------------------------------------

def verify(results, bat_capacity_kwh, tolerance_kwh=1e-3):
    """Check that the simulation results obey the laws of physics.

    Three checks are performed:
      1. Energy balance  -- at every timestep:
             pv_gen + discharge == demand + charge + load_shed  (within tolerance)
      2. SOC bounds      -- SOC must stay within [SOC_MIN, SOC_MAX] * capacity
      3. Load shedding   -- report total unmet energy and flag if non-zero

    Args:
        results:           DataFrame returned by run_simulation().
        bat_capacity_kwh:  Battery capacity used in the simulation (kWh).
        tolerance_kwh:     Max allowed energy imbalance per timestep (kWh).
                           Defaults to 1 Wh, which is negligible.

    Returns:
        passed: True if all checks pass, False otherwise.
    """
    print("=" * 55)
    print("VERIFICATION REPORT")
    print("=" * 55)
    passed = True

    # -- Check 1: hourly energy balance
    # Supply side: PV generation + battery discharge
    # Demand side: load demand + battery charging + load shed + curtailed PV
    # Curtailed PV is excess generation that can't be stored (battery full).
    supply = results["pv_gen_kw"] + results["discharge_kw"]
    demand = (results["demand_kw"] + results["charge_kw"]
              + results["load_shed_kw"] + results["curtail_kw"])
    imbalance = (supply - demand).abs()
    max_imbalance = imbalance.max()
    n_violations = (imbalance > tolerance_kwh).sum()

    if n_violations == 0:
        print(f"[PASS] Energy balance: max hourly imbalance = {max_imbalance:.2e} kWh")
    else:
        print(f"[FAIL] Energy balance: {n_violations} timesteps exceed tolerance "
              f"(max = {max_imbalance:.4f} kWh)")
        passed = False

    # -- Check 2: SOC bounds
    soc_lo_violations = (results["soc_kwh"] < SOC_MIN * bat_capacity_kwh - tolerance_kwh).sum()
    soc_hi_violations = (results["soc_kwh"] > SOC_MAX * bat_capacity_kwh + tolerance_kwh).sum()

    if soc_lo_violations == 0 and soc_hi_violations == 0:
        print(f"[PASS] SOC bounds: min = {results['soc_kwh'].min():.1f} kWh, "
              f"max = {results['soc_kwh'].max():.1f} kWh  "
              f"(capacity = {bat_capacity_kwh:.0f} kWh)")
    else:
        print(f"[FAIL] SOC bounds: {soc_lo_violations} below-min, "
              f"{soc_hi_violations} above-max violations")
        passed = False

    # -- Check 3: load shedding
    total_shed = results["load_shed_kw"].sum()   # kWh (since dt = 1 h)
    n_shed_hours = (results["load_shed_kw"] > 0).sum()

    if total_shed == 0:
        print("[PASS] Load shedding: zero -- design goal met")
    else:
        print(f"[WARN] Load shedding: {total_shed:.1f} kWh total over "
              f"{n_shed_hours} hours -- design goal NOT met")
        passed = False

    # -- Summary
    print("-" * 55)
    print(f"Overall: {'PASS' if passed else 'FAIL'}")
    print("=" * 55)
    return passed
