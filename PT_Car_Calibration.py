# -*- coding: utf-8 -*-
"""
Car calibration using a Prospect Theory (PT)-style model.

New input data: `Final_Lebanon_Data.csv` with columns:
  - id, time, xloc_kf, yloc_kf, lane_kf, speed_kf, acceleration_kf, length_smoothed, width_smoothed, class, run_id

We calibrate cars separately for each combination of:
  - run_id (run_index)
  - lane_kf (direction: east->west vs west->east)

Within each (run_id, lane_kf) subset we run GA calibration per `id` and save results into:
  - ./pt_car_calibration/run_{run_id}_lane_{lane_kf}/
"""

import numpy as np
import pandas as pd
import math
import random
import matplotlib.pyplot as plt
import os

##############################################################################
# 1) GLOBAL SETTINGS
##############################################################################

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(_SCRIPT_DIR, "Final_Lebanon_Data.csv")

NUM_NEAREST_NEIGHBORS = 8
SAMPLE_STEP = 1
MIN_PRESENCE = 120

POP_SIZE = 5
GENERATIONS = 10
MUTATION_RATE = 0.2
ELITISM_COUNT = 4
r2_threshold = 0.7

OUTPUT_DIR = "./pt_car_calibration"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Objective function weights: combined_error = WEIGHT_POSITION * position_SSE + WEIGHT_SPEED * speed_SSE
WEIGHT_POSITION = 1.0
WEIGHT_SPEED = 0.5

# Car PT: anticipation horizon (s) and collision threshold (m) — decoupled from dt to avoid myopic risk
T_ANTICIPATION = 2.0       # seconds ahead for collision evaluation (highway: 2–3 s)
COLLISION_THRESHOLD = 6.0  # min safe distance (m); car length + buffer
ACCEL_PENALTY_COEF = 0.5   # penalty for harsh acceleration in utility

##############################################################################
# 2) LOAD AND PREPROCESS DATA
##############################################################################

def load_and_preprocess(csv_path):
    """Load `Final_Lebanon_Data.csv` and map columns to internal names:
    object_ID = id, x_m = xloc_kf, y_m = yloc_kf, time = time.
    Keeps lane_kf and run_id for later subset calibration.
    """
    df = pd.read_csv(csv_path)

    # Required columns in the new dataset
    required = ["id", "time", "xloc_kf", "yloc_kf", "lane_kf", "run_id", "class"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Numeric coercion
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=required).copy()

    # Internal names expected by the rest of this script
    df["object_ID"] = df["id"]
    # xloc_kf / yloc_kf are already in meters in the new dataset
    df["x_m"] = df["xloc_kf"]
    df["y_m"] = df["yloc_kf"]

    # Sort for deterministic velocity computations and time grouping
    df = df.sort_values(by=["run_id", "lane_kf", "object_ID", "time"]).reset_index(drop=True)
    return df

##############################################################################
# 3) VELOCITIES FROM POSITION DIFFERENCES (per object_ID)
##############################################################################

def compute_velocities(df):
    """Add vx, vy (m/s) per row using finite difference per object_ID."""
    df = df.copy()
    df["vx"] = np.nan
    df["vy"] = np.nan
    for oid, g in df.groupby("object_ID"):
        g = g.sort_values("time")
        t = g["time"].values.astype(float)
        x = g["x_m"].values.astype(float)
        y = g["y_m"].values.astype(float)
        dt = np.diff(t)
        dx = np.diff(x)
        dy = np.diff(y)
        vx = np.zeros_like(x)
        vy = np.zeros_like(y)
        vx[1:] = dx / (dt + 1e-9)
        vy[1:] = dy / (dt + 1e-9)
        if len(dt) > 0:
            vx[0] = vx[1]
            vy[0] = vy[1]
        idx = df["object_ID"] == oid
        df.loc[idx, "vx"] = vx
        df.loc[idx, "vy"] = vy
    return df

##############################################################################
# 4) PARAMETER VECTOR (car-only: 1 collision weight + 4 PT params)
##############################################################################

def random_car_params():
    return [
        random.uniform(500, 2500),   # Wc_cc (car-car collision weight)
        random.uniform(1, 5),       # eta
        random.uniform(0.5, 10),    # xi
        random.uniform(0.2, 1.5),   # tau
        random.uniform(5, 35),      # v_pref (m/s, e.g. 18–35 m/s for highway)
    ]

def clamp_car_params(p):
    p[0] = min(max(p[0], 10), 5000)
    p[1] = min(max(p[1], 0.1), 10)
    p[2] = min(max(p[2], 0.1), 15)
    p[3] = min(max(p[3], 0.1), 3.0)
    p[4] = min(max(p[4], 1), 50)
    return p

def mutate_car_params(p, rate=0.2):
    for i in range(len(p)):
        if random.random() < rate:
            if i == 0:
                p[i] += random.uniform(-100, 100)
            elif i in [1, 2]:
                p[i] += random.uniform(-0.5, 0.5)
            elif i == 3:
                p[i] += random.uniform(-0.2, 0.2)
            else:
                p[i] += random.uniform(-2, 2)
    return clamp_car_params(p)

def crossover_car_params(p1, p2):
    idx = random.randint(1, len(p1) - 1)
    c1 = p1[:idx] + p2[idx:]
    c2 = p2[:idx] + p1[idx:]
    return clamp_car_params(c1), clamp_car_params(c2)

##############################################################################
# 5) PT-STYLE CHOICE FOR CAR — anticipation horizon, speed-based sigma, accel penalty
##############################################################################

def choose_car_velocity_direction(px, py, vx, vy, pvec, neighbors, dest_x, dest_y, dt=0.1):
    """Decoupled T_anticipation from dt to avoid myopic risk. Search over acceleration + angle. Returns (ax, ay)."""
    Wc_cc, eta, xi, tau, v_pref = pvec
    curr_speed = math.hypot(vx, vy)
    dx_dest = dest_x - px
    dy_dest = dest_y - py
    dist_to_dest = math.hypot(dx_dest, dy_dest)
    if dist_to_dest < 1e-6:
        goal_theta = math.atan2(vy, vx) if curr_speed >= 1e-9 else 0.0
    else:
        goal_theta = math.atan2(dy_dest, dx_dest)

    accel_candidates = np.linspace(-4.0, 2.0, 9)
    angle_candidates = np.linspace(goal_theta - math.radians(15), goal_theta + math.radians(15), 5)

    best_utility = -1e9
    best_v = curr_speed
    best_th = goal_theta

    def subjective_value(v_, th_):
        align = max(0.0, math.cos(th_ - goal_theta))
        if v_pref <= 1e-9:
            return 0.0
        ratio = v_ / v_pref
        denom = (1.0 + ratio) ** (xi / 2.0)
        return (eta * align) * (ratio / denom)

    def collision_prob(sp_, ag_):
        max_p = 0.0
        T = T_ANTICIPATION
        ex_px = px + sp_ * math.cos(ag_) * T
        ex_py = py + sp_ * math.sin(ag_) * T
        threshold = COLLISION_THRESHOLD
        sigma = 2.0 + 0.1 * sp_
        for (nx_, ny_, vx_n, vy_n) in neighbors:
            ex_nx = nx_ + vx_n * T
            ex_ny = ny_ + vy_n * T
            dist = math.hypot(ex_px - ex_nx, ex_py - ex_ny)
            z = (dist - threshold) / sigma
            p_col = 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))
            if p_col > max_p:
                max_p = p_col
        return max_p

    for a in accel_candidates:
        sp = max(0.0, curr_speed + a * dt)
        for ag in angle_candidates:
            val = subjective_value(sp, ag)
            p_col = collision_prob(sp, ag)
            w_c = Wc_cc if neighbors else 0.0
            utility = (1.0 - p_col) * val - (p_col * w_c)
            utility -= ACCEL_PENALTY_COEF * (a ** 2)
            if utility > best_utility:
                best_utility = utility
                best_v = sp
                best_th = ag

    vx_fin = best_v * math.cos(best_th)
    vy_fin = best_v * math.sin(best_th)
    ax = (vx_fin - vx) / dt
    ay = (vy_fin - vy) / dt
    return ax, ay

def pt_car_acceleration(px, py, vx, vy, pvec, neighbors, dest_x, dest_y, dt=0.1):
    return choose_car_velocity_direction(px, py, vx, vy, pvec, neighbors, dest_x, dest_y, dt)

##############################################################################
# 6) SINGLE-AGENT SIMULATION (car)
##############################################################################

def simulate_car_single_agent(px, py, vx, vy, pvec, neighbors, dest_x, dest_y, total_dt=1.0, substeps=5):
    h = total_dt / substeps
    _, _, tau, _ = pvec[1], pvec[2], pvec[3], pvec[4]
    x, y, vx_, vy_ = px, py, vx, vy
    wx, wy = 0.0, 0.0
    for _ in range(substeps):
        nb_list = [(n[0], n[1], n[2], n[3]) for n in neighbors]
        ax, ay = pt_car_acceleration(x, y, vx_, vy_, pvec, nb_list, dest_x, dest_y, dt=h)
        wx = wx * (1.0 - h / tau) + math.sqrt(h) * random.gauss(0, 1)
        wy = wy * (1.0 - h / tau) + math.sqrt(h) * random.gauss(0, 1)
        sigma_v = 0.1
        vx_ = vx_ + ax * h + sigma_v * wx
        vy_ = vy_ + ay * h + sigma_v * wy
        x += vx_ * h
        y += vy_ * h
        # Update neighbor positions for next substep (simple Euler)
        neighbors = [(
            nx + nvx * h, ny + nvy * h, nvx, nvy
        ) for (nx, ny, nvx, nvy) in neighbors]
    return x, y, vx_, vy_

##############################################################################
# 7) BUILD FRAME DATA (per time, 8 nearest neighbors per vehicle)
##############################################################################

def build_frame_data(df, num_nearest=NUM_NEAREST_NEIGHBORS, sample_step=SAMPLE_STEP):
    # Per-ID destination = last (x_m, y_m) for that ID in df
    id_last = df.groupby("object_ID").agg({"x_m": "last", "y_m": "last"}).to_dict("index")
    id_to_dest = {oid: (id_last[oid]["x_m"], id_last[oid]["y_m"]) for oid in id_last}

    frame_data = {}
    grouped = df.groupby("time")
    times_sorted = sorted(grouped.groups.keys())
    sampled = times_sorted[::sample_step]
    for t in sampled:
        g = grouped.get_group(t)
        user_list = []
        for _, row in g.iterrows():
            oid = row["object_ID"]
            dest_x, dest_y = id_to_dest.get(oid, (row["x_m"], row["y_m"]))
            user_list.append({
                "id": oid,
                "x": row["x_m"],
                "y": row["y_m"],
                "vx": row["vx"],
                "vy": row["vy"],
                "dest_x": dest_x,
                "dest_y": dest_y,
                "neighbors": [],
            })
        # For each vehicle, set neighbors = 8 nearest (by distance in meters)
        for i in range(len(user_list)):
            px_i, py_i = user_list[i]["x"], user_list[i]["y"]
            dists = []
            for j in range(len(user_list)):
                if i == j:
                    continue
                px_j, py_j = user_list[j]["x"], user_list[j]["y"]
                d = math.hypot(px_i - px_j, py_i - py_j)
                dists.append((d, j))
            dists.sort(key=lambda x: x[0])
            nbs = []
            for _, j in dists[:num_nearest]:
                u = user_list[j]
                nbs.append((u["x"], u["y"], u["vx"], u["vy"]))
            user_list[i]["neighbors"] = nbs
        frame_data[t] = user_list
    return frame_data

##############################################################################
# 8) METRICS
##############################################################################

def compute_car_metrics(frame_data, pvec, focus_id):
    """Evaluate metrics only for the target vehicle focus_id. R² uses step changes (Δx, Δy)."""
    times_list = sorted(frame_data.keys())
    if len(times_list) < 2:
        return {"MSE": 1e9, "RMSE": 1e9, "MAE": 1e9, "MAPE": 1e9, "NRMSE": 1e9, "SSE": 1e9, "R-squared": -999, "Error": 1e9}
    time_map = {t: {u["id"]: u for u in frame_data[t]} for t in times_list}
    step_err_dx, step_err_dy = [], []
    step_obs_dx, step_obs_dy = [], []
    speed_err_vx, speed_err_vy = [], []
    for i in range(len(times_list) - 1):
        t1, t2 = times_list[i], times_list[i + 1]
        dt = t2 - t1
        if dt <= 0:
            continue
        id_map1, id_map2 = time_map[t1], time_map[t2]
        if focus_id not in id_map1 or focus_id not in id_map2:
            continue
        u1, u2 = id_map1[focus_id], id_map2[focus_id]
        px1, py1 = u1["x"], u1["y"]
        vx1, vy1 = u1["vx"], u1["vy"]
        nb1 = u1["neighbors"]
        px2_obs, py2_obs = u2["x"], u2["y"]
        vx2_obs, vy2_obs = u2["vx"], u2["vy"]
        pxp, pyp, vxp, vyp = simulate_car_single_agent(px1, py1, vx1, vy1, pvec, nb1, u1["dest_x"], u1["dest_y"], total_dt=dt, substeps=5)
        # Step (change in position)
        dx_obs = px2_obs - px1
        dy_obs = py2_obs - py1
        dx_pred = pxp - px1
        dy_pred = pyp - py1
        step_err_dx.append(dx_pred - dx_obs)
        step_err_dy.append(dy_pred - dy_obs)
        step_obs_dx.append(dx_obs)
        step_obs_dy.append(dy_obs)
        # Speed errors (predicted vs observed next-step velocity)
        speed_err_vx.append(vxp - vx2_obs)
        speed_err_vy.append(vyp - vy2_obs)
    step_err_dx = np.array(step_err_dx)
    step_err_dy = np.array(step_err_dy)
    step_obs_dx = np.array(step_obs_dx)
    step_obs_dy = np.array(step_obs_dy)
    speed_err_vx = np.array(speed_err_vx)
    speed_err_vy = np.array(speed_err_vy)
    n = len(step_err_dx)
    if n == 0:
        return {"MSE": 1e9, "RMSE": 1e9, "MAE": 1e9, "MAPE": 1e9, "NRMSE": 1e9, "SSE": 1e9, "R-squared": -999, "Error": 1e9}
    # Position SSE (step changes) and speed SSE
    SSE_position = np.sum(step_err_dx ** 2 + step_err_dy ** 2)
    SSE_speed = np.sum(speed_err_vx ** 2 + speed_err_vy ** 2)
    # Weighted combined objective for fitness
    combined_SSE = WEIGHT_POSITION * SSE_position + WEIGHT_SPEED * SSE_speed
    weighted_MSE = combined_SSE / n
    # R² and position metrics unchanged (on position steps)
    SSE = SSE_position
    mean_dx = np.mean(step_obs_dx)
    mean_dy = np.mean(step_obs_dy)
    SStot = np.sum((step_obs_dx - mean_dx) ** 2 + (step_obs_dy - mean_dy) ** 2)
    r2 = 1.0 - (SSE / SStot) if SStot > 1e-9 else -999
    MSE = SSE / n
    RMSE = math.sqrt(MSE)
    MAE = np.mean(np.abs(np.concatenate([step_err_dx, step_err_dy])))
    step_obs_norm = np.hypot(step_obs_dx, step_obs_dy)
    step_pred_dx = step_obs_dx + step_err_dx
    step_pred_dy = step_obs_dy + step_err_dy
    step_pred_norm = np.hypot(step_pred_dx, step_pred_dy)
    mask = step_obs_norm > 1e-9
    MAPE = np.mean(np.abs((step_pred_norm[mask] - step_obs_norm[mask]) / step_obs_norm[mask])) * 100 if np.any(mask) else 1e9
    dx_range = step_obs_dx.max() - step_obs_dx.min() if step_obs_dx.size else 1e-9
    dy_range = step_obs_dy.max() - step_obs_dy.min() if step_obs_dy.size else 1e-9
    NRMSE = RMSE / (((dx_range + dy_range) * 0.5) if (dx_range + dy_range) > 0 else 1e-9)
    return {
        "MSE": MSE, "RMSE": RMSE, "MAE": MAE, "MAPE": MAPE,
        "NRMSE": NRMSE, "SSE": SSE, "R-squared": r2,
        "Error": 1.0 / (1.0 + weighted_MSE),
    }

##############################################################################
# 9) GENETIC ALGORITHM
##############################################################################

def evaluate_population(frame_data, population, focus_id):
    return [compute_car_metrics(frame_data, pvec, focus_id)["Error"] for pvec in population]

def run_ga_for_id(frame_data_sub, focus_id, pop_size=POP_SIZE, generations=GENERATIONS, r2_threshold=r2_threshold):
    population = [clamp_car_params(random_car_params()) for _ in range(pop_size)]
    best_vec, best_score = None, -1e9
    for gen in range(generations):
        scores = evaluate_population(frame_data_sub, population, focus_id)
        pop_sorted = sorted(zip(population, scores), key=lambda x: x[1], reverse=True)
        if pop_sorted[0][1] > best_score:
            best_score = pop_sorted[0][1]
            best_vec = pop_sorted[0][0]
        curr_metrics = compute_car_metrics(frame_data_sub, best_vec, focus_id)
        if curr_metrics["R-squared"] >= r2_threshold:
            print(f"Early stop gen {gen+1}: R² = {curr_metrics['R-squared']:.3f}")
            break
        new_pop = [pop_sorted[i][0] for i in range(ELITISM_COUNT)]
        while len(new_pop) < pop_size:
            p1, p2 = random.choice(pop_sorted)[0], random.choice(pop_sorted)[0]
            c1, c2 = crossover_car_params(p1, p2)
            new_pop.append(mutate_car_params(c1, MUTATION_RATE))
            if len(new_pop) < pop_size:
                new_pop.append(mutate_car_params(c2, MUTATION_RATE))
        population = new_pop[:pop_size]
        if (gen + 1) % 10 == 0:
            print(f"GA gen={gen+1}, best fitness={best_score:.5f}")
    final_metrics = compute_car_metrics(frame_data_sub, best_vec, focus_id)
    return best_vec, best_score, final_metrics

##############################################################################
# 10) PREDICTIONS FOR ONE VEHICLE
##############################################################################

def get_predictions_for_vehicle(frame_data_sub, params, focus_id):
    times_list = sorted(frame_data_sub.keys())
    if len(times_list) < 2:
        return pd.DataFrame([])
    time_dict = {t: {u["id"]: u for u in frame_data_sub[t]} for t in times_list}
    rows = []
    for i in range(len(times_list) - 1):
        t1, t2 = times_list[i], times_list[i + 1]
        dt = t2 - t1
        if dt <= 0:
            continue
        id_map1, id_map2 = time_dict[t1], time_dict[t2]
        if focus_id not in id_map1 or focus_id not in id_map2:
            continue
        u1, u2 = id_map1[focus_id], id_map2[focus_id]
        px1, py1 = u1["x"], u1["y"]
        vx1, vy1 = u1["vx"], u1["vy"]
        nb1 = u1["neighbors"]
        x2_obs, y2_obs = u2["x"], u2["y"]
        pxp, pyp, vxp, vyp = simulate_car_single_agent(px1, py1, vx1, vy1, params, nb1, u1["dest_x"], u1["dest_y"], total_dt=dt, substeps=5)
        rows.append({
            "id": focus_id, "time": t2,
            "x_obs": x2_obs, "y_obs": y2_obs,
            "vx_obs": u2["vx"], "vy_obs": u2["vy"],
            "x_pred": pxp, "y_pred": pyp,
            "vx_pred": vxp, "vy_pred": vyp,
        })
    return pd.DataFrame(rows)

##############################################################################
# 11) SAVE PLOT: 1 figure with 3 subplots (xy, time vs vx, time vs vy) — Actual vs PT
##############################################################################

def save_trajectory_plot(df_pred, agent_id, output_dir):
    """One figure with 3 subplots: (1) xy trajectory, (2) time vs x-speed, (3) time vs y-speed; Actual vs PT."""
    if df_pred.empty or len(df_pred) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    # 1) xy: Actual vs PT trajectory
    ax1 = axes[0]
    ax1.plot(df_pred["x_obs"], df_pred["y_obs"], "b-o", label="Actual", markersize=4)
    ax1.plot(df_pred["x_pred"], df_pred["y_pred"], "r-x", label="PT simulated", markersize=4)
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_title("xy trajectory")
    ax1.legend()
    ax1.axis("equal")
    ax1.grid(True, alpha=0.3)
    # 2) time vs x-speed (vx)
    ax2 = axes[1]
    ax2.plot(df_pred["time"], df_pred["vx_obs"], "b-o", label="Actual vx", markersize=4)
    ax2.plot(df_pred["time"], df_pred["vx_pred"], "r-x", label="PT simulated vx", markersize=4)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("vx (m/s)")
    ax2.set_title("Time vs x-speed")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    # 3) time vs y-speed (vy)
    ax3 = axes[2]
    ax3.plot(df_pred["time"], df_pred["vy_obs"], "b-o", label="Actual vy", markersize=4)
    ax3.plot(df_pred["time"], df_pred["vy_pred"], "r-x", label="PT simulated vy", markersize=4)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("vy (m/s)")
    ax3.set_title("Time vs y-speed")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    fig.suptitle(f"Vehicle ID {agent_id} — Actual vs PT simulated", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"trajectory_id_{agent_id}.png")
    plt.savefig(out_path)
    plt.close()

##############################################################################
# 12) MAIN: load → preprocess → calibrate ALL IDs → save one CSV + plot per ID
##############################################################################

def main():
    CAR_CLASS_CODE = 1.0
    print("Loading and preprocessing CSV...")
    df = load_and_preprocess(CSV_PATH)
    print(f"Rows after preprocess: {len(df)}")

    df = df[df["class"] == CAR_CLASS_CODE].copy()
    print(f"Rows after car class filter (class={CAR_CLASS_CODE}): {len(df)}")

    print("Computing velocities...")
    df = compute_velocities(df)

    runs = sorted(df["run_id"].unique().tolist())
    lanes = sorted(df["lane_kf"].unique().tolist())
    print(f"Found run_id values: {runs}")
    print(f"Found lane_kf values: {lanes}")

    param_names = ["Wc_cc", "eta", "xi", "tau", "v_pref"]
    any_calibrated = False

    for run_id in runs:
        for lane_val in lanes:
            df_combo = df[(df["run_id"] == run_id) & (df["lane_kf"] == lane_val)].copy()
            if df_combo.empty:
                continue

            # output folder for this (run_id, lane_kf)
            lane_tag = str(lane_val).replace(".", "_")
            run_tag = str(run_id).replace(".", "_")
            out_dir_combo = os.path.join(OUTPUT_DIR, f"run_{run_tag}_lane_{lane_tag}")
            os.makedirs(out_dir_combo, exist_ok=True)

            counts = df_combo.groupby("object_ID").size()
            candidates = counts[counts >= MIN_PRESENCE].index.tolist()
            if not candidates:
                print(f"Skip run_id={run_id}, lane_kf={lane_val}: no IDs with >= MIN_PRESENCE={MIN_PRESENCE}.")
                continue

            any_calibrated = True
            print(f"\nCalibrating combo run_id={run_id}, lane_kf={lane_val} -> {len(candidates)} vehicles")

            all_results = []
            all_predictions = []

            for k, agent_id in enumerate(candidates):
                print(f"[{k+1}/{len(candidates)}] Calibrating object_ID={agent_id} (rows={counts[agent_id]})")
                times_id = df_combo[df_combo["object_ID"] == agent_id]["time"].unique()
                df_sub = df_combo[df_combo["time"].isin(times_id)].copy()
                frame_data_sub = build_frame_data(df_sub, num_nearest=NUM_NEAREST_NEIGHBORS, sample_step=SAMPLE_STEP)
                if len(frame_data_sub) < 2:
                    print("  Skip: not enough frames.")
                    continue

                best_vec, best_fit, best_mets = run_ga_for_id(frame_data_sub, agent_id, r2_threshold=r2_threshold)

                rowdict = {"id": agent_id, "best_fitness": best_fit, **best_mets}
                for i, name in enumerate(param_names):
                    rowdict[name] = best_vec[i]
                all_results.append(rowdict)

                df_pred = get_predictions_for_vehicle(frame_data_sub, best_vec, agent_id)
                if not df_pred.empty:
                    all_predictions.append(df_pred)
                    save_trajectory_plot(df_pred, agent_id, out_dir_combo)
                    print(f"  Saved plot: trajectory_id_{agent_id}.png")

            # Save combo results
            df_res = pd.DataFrame(all_results)
            out_csv = os.path.join(out_dir_combo, "pt_car_calib_all_ids.csv")
            df_res.to_csv(out_csv, index=False)
            print(f"Saved combo results: {out_csv} ({len(df_res)} rows)")

            if all_predictions:
                df_pred_all = pd.concat(all_predictions, ignore_index=True)
                out_pred_csv = os.path.join(out_dir_combo, "pt_car_predictions_all_ids.csv")
                df_pred_all.to_csv(out_pred_csv, index=False)
                print(f"Saved combo predictions: {out_pred_csv}")

    if not any_calibrated:
        print("No calibration ran. Check MIN_PRESENCE / class filtering / run_id-lane_kf values.")

    print("Done.")

if __name__ == "__main__":
    main()
