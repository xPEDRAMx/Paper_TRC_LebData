# -*- coding: utf-8 -*-
"""
Highway simulation using calibrated PT car model.

For each ID that has calibration results:
  - START: initial position (first x_m, y_m in data) and initial velocity (vx, vy at first time), at that ID's starting time (first frame).
  - DESTINATION: last position (last x_m, y_m in data) for that ID.
  - PARAMETERS: that ID's calibrated parameters only (Wc_cc, eta, xi, tau, v_pref from pt_car_calib_all_ids.csv).

All vehicles are simulated together with the same PT model used in calibration; each uses its own parameters and its own start/destination.
"""

import numpy as np
import pandas as pd
import math
import os
import matplotlib.pyplot as plt
from collections import defaultdict

# Import from calibration module (same preprocessing and PT choice)
from PT_Car_Calibration import (
    load_and_preprocess,
    compute_velocities,
    choose_car_velocity_direction,
    NUM_NEAREST_NEIGHBORS,
)

##############################################################################
# PATHS AND SETTINGS
##############################################################################

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(_SCRIPT_DIR, "Final_Direction_1_DATA_1_.csv")
CALIB_CSV = os.path.join(_SCRIPT_DIR, "pt_car_calibration", "pt_car_calib_all_ids.csv")
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "pt_car_simulation")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Must match calibration: same frame filter and same integration (substeps)
FRAME_FILTER_MOD = 5   # calibration uses (frame_ID % 5) == 0 → 6 pts/sec, dt = 1/6 s
SIM_DT = 1.0 / 6.0     # 1/6 s between steps to match filtered data (frames 0,5,10,...)
SUBSTEPS = 5           # same as calibration simulate_car_single_agent(..., substeps=5)
PARAM_NAMES = ["Wc_cc", "eta", "xi", "tau", "v_pref"]

# Diagnostic: print every N steps how many vehicles are active and how many neighbors they have (set 0 to disable)
DIAG_INTERACTION_EVERY_N_STEPS = 100

##############################################################################
# LOAD CALIBRATION
##############################################################################

def load_calibration(calib_path):
    """Return dict id -> pvec (list of 5 params: Wc_cc, eta, xi, tau, v_pref)."""
    df = pd.read_csv(calib_path)
    id_to_pvec = {}
    for _, row in df.iterrows():
        oid = row["id"]
        id_to_pvec[oid] = [row[n] for n in PARAM_NAMES]
    return id_to_pvec

##############################################################################
# BUILD PER-ID: INITIAL STATE, DESTINATION, START/END TIME (from data)
##############################################################################

def build_actual_and_meta(df, id_to_pvec):
    """
    Only use IDs that have calibration results.
    For each such ID:
      - Initial state = first row (by time): t_start, x0, y0, vx0, vy0.
      - Destination = last row: x_last, y_last.
    Return df (filtered), id_to_initial_state, id_to_dest, id_to_t_end, actual_trajs.
    """
    ids_calib = set(id_to_pvec.keys())
    df = df[df["object_ID"].isin(ids_calib)].copy()
    df = df.sort_values(["object_ID", "time"]).reset_index(drop=True)

    # Destination = last position for that ID
    id_last = df.groupby("object_ID").agg({"x_m": "last", "y_m": "last"}).to_dict("index")
    id_to_dest = {oid: (id_last[oid]["x_m"], id_last[oid]["y_m"]) for oid in id_last}

    # Initial state = first row (by time) for that ID: (t_start, x0, y0, vx0, vy0)
    id_to_initial_state = {}
    id_to_t_end = {}
    for oid in ids_calib:
        g = df[df["object_ID"] == oid].sort_values("time")
        if g.empty:
            continue
        first = g.iloc[0]
        id_to_initial_state[oid] = (
            float(first["time"]),
            float(first["x_m"]), float(first["y_m"]),
            float(first["vx"]), float(first["vy"]),
        )
        id_to_t_end[oid] = float(g.iloc[-1]["time"])

    actual_trajs = defaultdict(list)
    for oid in ids_calib:
        g = df[df["object_ID"] == oid]
        for _, row in g.iterrows():
            actual_trajs[oid].append({
                "t": row["time"], "x": row["x_m"], "y": row["y_m"],
                "vx": row["vx"], "vy": row["vy"],
            })
        actual_trajs[oid].sort(key=lambda p: p["t"])

    # Time grid = sorted unique times in data (same as calibration's frame_data keys)
    time_grid = sorted(df["time"].unique())
    return df, id_to_initial_state, id_to_dest, id_to_t_end, actual_trajs, time_grid


def build_v_pref_per_id(id_to_pvec, id_to_initial_state, id_to_dest, id_to_t_end):
    """
    v_pref for each ID: use calibrated v_pref if present and > 0;
    else use (distance from initial position to destination) / (t_end - t_start).
    Returns id_to_pvec_eff with pvec[4] = v_pref set accordingly.
    """
    id_to_pvec_eff = {}
    for oid in id_to_pvec:
        pvec = list(id_to_pvec[oid])
        try:
            v_calib = float(pvec[4])
        except (TypeError, ValueError):
            v_calib = 0.0
        t_start, x0, y0, _, _ = id_to_initial_state[oid]
        t_end = id_to_t_end[oid]
        dest_x, dest_y = id_to_dest[oid]
        dist = math.hypot(dest_x - x0, dest_y - y0)
        duration = t_end - t_start
        if v_calib > 1e-9:
            v_pref = v_calib
        else:
            v_pref = (dist / duration) if duration > 1e-9 else 5.0
        pvec[4] = max(0.5, v_pref)
        id_to_pvec_eff[oid] = pvec
    return id_to_pvec_eff

##############################################################################
# MULTI-AGENT SIMULATION (same PT model + same integration as calibration)
##############################################################################

def run_simulation(id_to_pvec, id_to_initial_state, id_to_dest, id_to_t_end, time_grid, substeps=SUBSTEPS):
    """
    Simulate all vehicles with the same PT model and integration as calibration.
    - Same data time grid (time_grid = sorted unique times from data).
    - Each step t -> t_next: use total_dt = t_next - t, split into substeps (h = total_dt/substeps).
    - Each substep: compute PT acceleration with dt=h, update all states, then advance neighbor positions.
    """
    all_ids = list(id_to_pvec.keys())
    state = {}
    sim_trajs = defaultdict(list)

    for idx in range(len(time_grid) - 1):
        t_cur = time_grid[idx]
        t_next = time_grid[idx + 1]
        total_dt = t_next - t_cur
        if total_dt <= 0:
            continue
        h = total_dt / substeps

        # Each vehicle enters at its own first appearance time (e.g. id=1 at t=0, id=10 at t=20)
        for oid in all_ids:
            if oid in state:
                continue
            t_start, x0, y0, vx0, vy0 = id_to_initial_state[oid]
            if t_cur < t_start - 1e-9:
                continue
            state[oid] = [x0, y0, vx0, vy0]
            sim_trajs[oid].append({"t": t_start, "x": x0, "y": y0, "vx": vx0, "vy": vy0})

        active = [
            i for i in all_ids
            if i in state and id_to_initial_state[i][0] <= t_cur <= id_to_t_end[i]
        ]
        if not active:
            continue

        # Substeps: each vehicle gets PT acceleration from current positions of all active;
        # interaction = 8 nearest neighbors (by distance) from current state; PT uses them for collision_prob.
        if DIAG_INTERACTION_EVERY_N_STEPS > 0 and idx % DIAG_INTERACTION_EVERY_N_STEPS == 0:
            n_neighbors_list = []
            min_dist_list = []
            for i in active:
                px, py = state[i][0], state[i][1]
                dists = []
                for j in active:
                    if j == i:
                        continue
                    d = math.hypot(px - state[j][0], py - state[j][1])
                    dists.append((d, j))
                dists.sort(key=lambda x: x[0])
                n_neighbors_list.append(min(len(dists), NUM_NEAREST_NEIGHBORS))
                if dists:
                    min_dist_list.append(dists[0][0])
            n_active = len(active)
            mean_nb = sum(n_neighbors_list) / len(n_neighbors_list) if n_neighbors_list else 0
            mean_min_d = sum(min_dist_list) / len(min_dist_list) if min_dist_list else float("nan")
            print(f"  t={t_cur:.1f}s: n_active={n_active}, mean_neighbors={mean_nb:.1f}, mean_min_dist={mean_min_d:.1f}m")

        for _ in range(substeps):
            # Current positions/velocities for this substep (updated each substep so neighbors move)
            positions = {i: (state[i][0], state[i][1]) for i in active}
            accelerations = {}
            for i in active:
                px, py, vx, vy = state[i]
                dest_x, dest_y = id_to_dest[i]
                dists = []
                for j in active:
                    if j == i:
                        continue
                    dists.append((math.hypot(px - positions[j][0], py - positions[j][1]), j))
                dists.sort(key=lambda x: x[0])
                # 8 nearest in (x, y, vx, vy) — PT uses these for collision probability
                neighbors = [(
                    state[j][0], state[j][1], state[j][2], state[j][3]
                ) for _, j in dists[:NUM_NEAREST_NEIGHBORS]]
                pvec = id_to_pvec[i]
                ax, ay = choose_car_velocity_direction(
                    px, py, vx, vy, pvec, neighbors, dest_x, dest_y, dt=h
                )
                accelerations[i] = (ax, ay)

            for i in active:
                x, y, vx, vy = state[i]
                ax, ay = accelerations[i]
                state[i] = [
                    x + vx * h,
                    y + vy * h,
                    vx + ax * h,
                    vy + ay * h,
                ]
            # Neighbor positions for next substep are already in state (updated above)

        for i in active:
            sim_trajs[i].append({
                "t": t_next, "x": state[i][0], "y": state[i][1],
                "vx": state[i][2], "vy": state[i][3],
            })

    return dict(sim_trajs)

##############################################################################
# INTERPOLATE SIM TO ACTUAL TIME POINTS (for error metrics)
##############################################################################

def interpolate_traj(traj_list, t_query):
    """Linear interpolation. traj_list = list of {t, x, y, vx, vy} sorted by t."""
    if not traj_list:
        return None
    ts = np.array([p["t"] for p in traj_list])
    if t_query <= ts[0]:
        p = traj_list[0]
        return (p["x"], p["y"], p["vx"], p["vy"])
    if t_query >= ts[-1]:
        p = traj_list[-1]
        return (p["x"], p["y"], p["vx"], p["vy"])
    i = np.searchsorted(ts, t_query)
    if i == 0:
        i = 1
    t0, t1 = traj_list[i - 1]["t"], traj_list[i]["t"]
    alpha = (t_query - t0) / (t1 - t0) if t1 > t0 else 1.0
    p0, p1 = traj_list[i - 1], traj_list[i]
    return (
        p0["x"] + alpha * (p1["x"] - p0["x"]),
        p0["y"] + alpha * (p1["y"] - p0["y"]),
        p0["vx"] + alpha * (p1["vx"] - p0["vx"]),
        p0["vy"] + alpha * (p1["vy"] - p0["vy"]),
    )

##############################################################################
# PLOTS
##############################################################################

def plot_per_id(actual_trajs, sim_trajs, output_dir, max_ids=50):
    """One figure per ID: 3 subplots (xy, time vs vx, time vs vy) actual vs simulated."""
    ids = sorted(sim_trajs.keys())
    if len(ids) > max_ids:
        ids = ids[:max_ids]
    for oid in ids:
        act = actual_trajs.get(oid, [])
        sim = sim_trajs.get(oid, [])
        if not sim:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        if act:
            t_act = [p["t"] for p in act]
            x_act, y_act = [p["x"] for p in act], [p["y"] for p in act]
            vx_act, vy_act = [p["vx"] for p in act], [p["vy"] for p in act]
            axes[0].plot(x_act, y_act, "b-o", label="Actual", markersize=3)
            axes[1].plot(t_act, vx_act, "b-o", label="Actual vx", markersize=3)
            axes[2].plot(t_act, vy_act, "b-o", label="Actual vy", markersize=3)
        t_sim = [p["t"] for p in sim]
        x_sim = [p["x"] for p in sim]
        y_sim = [p["y"] for p in sim]
        vx_sim = [p["vx"] for p in sim]
        vy_sim = [p["vy"] for p in sim]
        axes[0].plot(x_sim, y_sim, "r-", label="Simulated", linewidth=1.5)
        axes[1].plot(t_sim, vx_sim, "r-", label="Simulated vx", linewidth=1.5)
        axes[2].plot(t_sim, vy_sim, "r-", label="Simulated vy", linewidth=1.5)
        axes[0].set_xlabel("x (m)")
        axes[0].set_ylabel("y (m)")
        axes[0].set_title("xy trajectory")
        axes[0].legend()
        axes[0].axis("equal")
        axes[0].grid(True, alpha=0.3)
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("vx (m/s)")
        axes[1].set_title("Time vs x-speed")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[2].set_xlabel("Time (s)")
        axes[2].set_ylabel("vy (m/s)")
        axes[2].set_title("Time vs y-speed")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        fig.suptitle(f"Vehicle ID {oid} — Actual vs Simulated", y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"simulation_id_{oid}.png"), bbox_inches="tight")
        plt.close()
    print(f"Saved {len(ids)} per-ID plots (max_ids={max_ids}).")

def plot_all_trajectories_xy(actual_trajs, sim_trajs, output_dir):
    """Single plot: all actual trajectories (blue) and all simulated (red) in xy."""
    fig, ax = plt.subplots(figsize=(10, 8))
    for oid, act in actual_trajs.items():
        if not act:
            continue
        x = [p["x"] for p in act]
        y = [p["y"] for p in act]
        ax.plot(x, y, "b-", alpha=0.4, linewidth=0.8)
    for oid, sim in sim_trajs.items():
        if not sim:
            continue
        x = [p["x"] for p in sim]
        y = [p["y"] for p in sim]
        ax.plot(x, y, "r-", alpha=0.4, linewidth=0.8)
    ax.plot([], [], "b-", label="Actual", linewidth=2)
    ax.plot([], [], "r-", label="Simulated", linewidth=2)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("All trajectories — Actual (blue) vs Simulated (red)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "all_trajectories_xy.png"), bbox_inches="tight")
    plt.close()
    print("Saved all_trajectories_xy.png")

def compute_errors_at_actual_times(actual_trajs, sim_trajs):
    """For each actual point, interpolate sim and compute position/speed errors. Return lists for histograms."""
    pos_errors, vx_errors, vy_errors = [], [], []
    for oid, act in actual_trajs.items():
        sim = sim_trajs.get(oid, [])
        if not sim:
            continue
        for p in act:
            t, xa, ya, vxa, vya = p["t"], p["x"], p["y"], p["vx"], p["vy"]
            interp = interpolate_traj(sim, t)
            if interp is None:
                continue
            xs, ys, vxs, vys = interp
            pos_errors.append(math.hypot(xs - xa, ys - ya))
            vx_errors.append(vxs - vxa)
            vy_errors.append(vys - vya)
    return pos_errors, vx_errors, vy_errors

def plot_error_distributions(pos_errors, vx_errors, vy_errors, output_dir):
    """Histograms of position error and velocity errors."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    if pos_errors:
        axes[0].hist(pos_errors, bins=50, edgecolor="black", alpha=0.7)
        axes[0].axvline(np.mean(pos_errors), color="red", linestyle="--", label=f"Mean={np.mean(pos_errors):.3f} m")
    axes[0].set_xlabel("Position error (m)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Position error (actual vs sim)")
    axes[0].legend()
    if vx_errors:
        axes[1].hist(vx_errors, bins=50, edgecolor="black", alpha=0.7)
        axes[1].axvline(np.mean(vx_errors), color="red", linestyle="--", label=f"Mean={np.mean(vx_errors):.3f}")
    axes[1].set_xlabel("vx error (m/s)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("vx error")
    axes[1].legend()
    if vy_errors:
        axes[2].hist(vy_errors, bins=50, edgecolor="black", alpha=0.7)
        axes[2].axvline(np.mean(vy_errors), color="red", linestyle="--", label=f"Mean={np.mean(vy_errors):.3f}")
    axes[2].set_xlabel("vy error (m/s)")
    axes[2].set_ylabel("Count")
    axes[2].set_title("vy error")
    axes[2].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_distributions.png"), bbox_inches="tight")
    plt.close()
    print("Saved error_distributions.png")

def plot_error_vs_time(actual_trajs, sim_trajs, output_dir):
    """Position error and speed error vs time (averaged across vehicles at each time)."""
    time_to_errors = defaultdict(lambda: {"pos": [], "vx": [], "vy": []})
    for oid, act in actual_trajs.items():
        sim = sim_trajs.get(oid, [])
        if not sim:
            continue
        for p in act:
            t = p["t"]
            interp = interpolate_traj(sim, t)
            if interp is None:
                continue
            xs, ys, vxs, vys = interp
            time_to_errors[t]["pos"].append(math.hypot(xs - p["x"], ys - p["y"]))
            time_to_errors[t]["vx"].append(vxs - p["vx"])
            time_to_errors[t]["vy"].append(vys - p["vy"])
    times = sorted(time_to_errors.keys())
    mean_pos = [np.mean(time_to_errors[t]["pos"]) if time_to_errors[t]["pos"] else np.nan for t in times]
    mean_vx = [np.mean(time_to_errors[t]["vx"]) if time_to_errors[t]["vx"] else np.nan for t in times]
    mean_vy = [np.mean(time_to_errors[t]["vy"]) if time_to_errors[t]["vy"] else np.nan for t in times]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(times, mean_pos, "b-o", markersize=3)
    axes[0].set_ylabel("Mean position error (m)")
    axes[0].set_title("Error vs time (mean across vehicles)")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(times, mean_vx, "b-o", markersize=3)
    axes[1].set_ylabel("Mean vx error (m/s)")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(times, mean_vy, "b-o", markersize=3)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Mean vy error (m/s)")
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_vs_time.png"), bbox_inches="tight")
    plt.close()
    print("Saved error_vs_time.png")

def save_simulation_csv(sim_trajs, output_dir):
    """Save simulated trajectories to CSV for later use."""
    rows = []
    for oid, traj in sim_trajs.items():
        for p in traj:
            rows.append({"id": oid, "time": p["t"], "x": p["x"], "y": p["y"], "vx": p["vx"], "vy": p["vy"]})
    df = pd.DataFrame(rows)
    path = os.path.join(output_dir, "simulated_trajectories.csv")
    df.to_csv(path, index=False)
    print(f"Saved {path} ({len(rows)} rows)")

def plot_actual_vs_sim_scatter(actual_trajs, sim_trajs, output_dir):
    """Scatter: actual x vs sim x, actual y vs sim y (at actual time points)."""
    x_act, x_sim, y_act, y_sim = [], [], [], []
    for oid, act in actual_trajs.items():
        sim = sim_trajs.get(oid, [])
        if not sim:
            continue
        for p in act:
            interp = interpolate_traj(sim, p["t"])
            if interp is None:
                continue
            xs, ys, _, _ = interp
            x_act.append(p["x"])
            x_sim.append(xs)
            y_act.append(p["y"])
            y_sim.append(ys)
    if not x_act:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].scatter(x_act, x_sim, alpha=0.3, s=5)
    mn, mx = min(x_act + x_sim), max(x_act + x_sim)
    axes[0].plot([mn, mx], [mn, mx], "r--", label="y=x")
    axes[0].set_xlabel("Actual x (m)")
    axes[0].set_ylabel("Simulated x (m)")
    axes[0].set_title("Actual vs Simulated x")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    mn, mx = min(y_act + y_sim), max(y_act + y_sim)
    axes[1].scatter(y_act, y_sim, alpha=0.3, s=5)
    axes[1].plot([mn, mx], [mn, mx], "r--", label="y=x")
    axes[1].set_xlabel("Actual y (m)")
    axes[1].set_ylabel("Simulated y (m)")
    axes[1].set_title("Actual vs Simulated y")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "actual_vs_sim_scatter.png"), bbox_inches="tight")
    plt.close()
    print("Saved actual_vs_sim_scatter.png")

def save_summary_errors(pos_errors, vx_errors, vy_errors, output_dir):
    """Write summary stats of errors to CSV."""
    if not pos_errors:
        return
    df = pd.DataFrame([{
        "metric": "position_error_m",
        "mean": np.mean(pos_errors),
        "std": np.std(pos_errors),
        "median": np.median(pos_errors),
    }, {
        "metric": "vx_error_m_s",
        "mean": np.mean(vx_errors),
        "std": np.std(vx_errors),
        "median": np.median(vx_errors),
    }, {
        "metric": "vy_error_m_s",
        "mean": np.mean(vy_errors),
        "std": np.std(vy_errors),
        "median": np.median(vy_errors),
    }])
    df.to_csv(os.path.join(output_dir, "simulation_error_summary.csv"), index=False)
    print("Saved simulation_error_summary.csv")

##############################################################################
# MAIN
##############################################################################

def main():
    print("Loading calibration...")
    id_to_pvec = load_calibration(CALIB_CSV)
    print(f"Loaded params for {len(id_to_pvec)} vehicles.")

    print("Loading and preprocessing data (same filter as calibration: frame_ID % 5)...")
    df = load_and_preprocess(CSV_PATH)
    df = df[(df["frame_ID"].astype(int) % FRAME_FILTER_MOD) == 0].copy()
    df = df.reset_index(drop=True)
    if "class" in df.columns:
        df = df[df["class"] == 1.0].copy()
    df = compute_velocities(df)

    df, id_to_initial_state, id_to_dest, id_to_t_end, actual_trajs, time_grid = build_actual_and_meta(df, id_to_pvec)
    print(f"Actual trajectories for {len(actual_trajs)} vehicles.")
    print(f"  Time grid: {len(time_grid)} points, dt ≈ {time_grid[1]-time_grid[0]:.4f} s (must match calibration).")
    print("  Each vehicle enters at its own first data time (e.g. id=1 at t=0, id=10 at t=20).")
    starts = sorted([(id_to_initial_state[i][0], i) for i in id_to_initial_state])
    if len(starts) <= 10:
        print("  Start times:", [(t, id) for t, id in starts])
    else:
        print("  Start times (first 5):", starts[:5], "... (last 5):", starts[-5:])

    # v_pref: use calibrated value if present and > 0, else (initial→dest distance) / (t_end - t_start)
    id_to_pvec_eff = build_v_pref_per_id(id_to_pvec, id_to_initial_state, id_to_dest, id_to_t_end)
    print("Running multi-agent simulation (same PT + substeps as calibration, v_pref from calib or distance/time)...")
    sim_trajs = run_simulation(id_to_pvec_eff, id_to_initial_state, id_to_dest, id_to_t_end, time_grid, substeps=SUBSTEPS)
    print(f"Simulation done. {len(sim_trajs)} vehicles.")

    print("Saving simulation CSV...")
    save_simulation_csv(sim_trajs, OUTPUT_DIR)

    print("Generating plots...")
    plot_per_id(actual_trajs, sim_trajs, OUTPUT_DIR, max_ids=100)
    plot_all_trajectories_xy(actual_trajs, sim_trajs, OUTPUT_DIR)
    pos_errors, vx_errors, vy_errors = compute_errors_at_actual_times(actual_trajs, sim_trajs)
    if pos_errors:
        plot_error_distributions(pos_errors, vx_errors, vy_errors, OUTPUT_DIR)
        plot_error_vs_time(actual_trajs, sim_trajs, OUTPUT_DIR)
        plot_actual_vs_sim_scatter(actual_trajs, sim_trajs, OUTPUT_DIR)
        save_summary_errors(pos_errors, vx_errors, vy_errors, OUTPUT_DIR)
        print(f"Summary: mean position error = {np.mean(pos_errors):.3f} m, mean |vx| error = {np.mean(np.abs(vx_errors)):.3f}, mean |vy| = {np.mean(np.abs(vy_errors)):.3f}")
    print("Done. Outputs in:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
