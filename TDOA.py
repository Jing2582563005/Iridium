# -*- coding: utf-8 -*-
"""
Iridium TDOA Positioning
------------------------
功能：
1. 读取 beam_to_sats 文件夹下所有 parsed 文件
2. 从 sat / xyz / 时间字段中构造观测
3. 按时间窗口形成历元
4. 先用 TDOA + Gauss-Newton(LMS) 求初始位置
5. 再用 EKF 逐历元细化位置
6. 输出最终 ECEF / LLA 结果，并保存每个历元的结果

使用示例：
python TDOA.py

如果你想指定参数：
python TDOA.py --input "D:\\Code\\Iridium\\Iridium TDOA\\beam_to_sats" ^
               --obs-field int_time ^
               --time-scale 0.001 ^
               --epoch-window 1.0 ^
               --min-sats 4

注意：
1. 你必须确认“时间字段”到底该用 int_time 还是 rec_ts。
   默认这里用 int_time。
2. 你必须确认 int_time 的单位：
   - 如果 int_time 是毫秒，time-scale = 1e-3
   - 如果 int_time 是秒，time-scale = 1.0
3. 这个算法默认接收机是静止的（与你参考文献一致）。
4. 如果你的不同 parsed 文件并不共享同一时间基准，那 TDOA 会直接翻车。
   这不是代码问题，是数据物理意义不成立。
"""

import os
import re
import glob
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# =========================
# 常量
# =========================
C = 299792458.0  # 光速 m/s

# WGS84
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


# =========================
# 坐标转换
# =========================
def ecef_to_lla(x, y, z):
    """
    ECEF -> LLA
    返回: lat_deg, lon_deg, alt_m
    """
    lon = math.atan2(y, x)
    p = math.sqrt(x * x + y * y)

    lat = math.atan2(z, p * (1 - WGS84_E2))
    for _ in range(10):
        sin_lat = math.sin(lat)
        N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat * sin_lat)
        alt = p / math.cos(lat) - N
        lat_new = math.atan2(z, p * (1 - WGS84_E2 * N / (N + alt)))
        if abs(lat_new - lat) < 1e-12:
            lat = lat_new
            break
        lat = lat_new

    sin_lat = math.sin(lat)
    N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat * sin_lat)
    alt = p / math.cos(lat) - N

    return math.degrees(lat), math.degrees(lon), alt


def lla_to_ecef(lat_deg, lon_deg, alt_m):
    """
    LLA -> ECEF
    """
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    cos_lon = math.cos(lon)
    sin_lon = math.sin(lon)

    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (N + alt_m) * cos_lat * cos_lon
    y = (N + alt_m) * cos_lat * sin_lon
    z = (N * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=float)


# =========================
# 数据解析
# =========================
def parse_xyz_km(xyz_str):
    """
    解析形如 '-3603,+4070,+4648'
    返回单位: m
    """
    parts = xyz_str.strip().split(",")
    if len(parts) != 3:
        raise ValueError(f"无法解析 xyz: {xyz_str}")
    vals_km = [float(p) for p in parts]
    return np.array(vals_km, dtype=float) * 1000.0


def parse_rec_ts(rec_ts):
    """
    解析类似 p-1768899774 / p1768899774 / 1768899774
    返回 float 秒
    """
    s = str(rec_ts).strip()
    m = re.search(r'(-?\d+(\.\d+)?)', s)
    if not m:
        raise ValueError(f"无法解析 rec_ts: {rec_ts}")
    return float(m.group(1))


def parse_time_value(v, field_name):
    """
    统一解析时间字段
    """
    if field_name == "rec_ts":
        return parse_rec_ts(v)
    else:
        # int_time 等字段
        return float(str(v).strip())


def read_one_parsed_file(file_path, obs_field="int_time", time_scale=1.0):
    """
    读取单个 parsed 文件
    输出 DataFrame columns:
    [source_file, sat, obs_time_s, x, y, z, raw_time]
    """
    # 尝试用空白分隔读取（tab / 多空格 都能吃）
    df = pd.read_csv(file_path, sep=r"\s+", engine="python")

    required_cols = {"sat", "xyz", obs_field}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(
            f"文件 {file_path} 缺少必要列。"
            f"需要至少包含 {required_cols}，实际列为 {list(df.columns)}"
        )

    rows = []
    for _, row in df.iterrows():
        try:
            sat = int(row["sat"])
            xyz_m = parse_xyz_km(row["xyz"])
            raw_time = parse_time_value(row[obs_field], obs_field)
            obs_time_s = raw_time * time_scale if obs_field != "rec_ts" else raw_time * time_scale

            rows.append({
                "source_file": os.path.basename(file_path),
                "sat": sat,
                "obs_time_s": obs_time_s,
                "raw_time": raw_time,
                "x": xyz_m[0],
                "y": xyz_m[1],
                "z": xyz_m[2],
            })
        except Exception as e:
            print(f"[WARN] 跳过异常行: file={file_path}, err={e}")

    return pd.DataFrame(rows)


def load_all_observations(input_dir, obs_field="int_time", time_scale=1.0):
    """
    读取目录下所有 parsed
    """
    pattern = str(Path(input_dir) / "*.parsed")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"在 {input_dir} 下没有找到 .parsed 文件")

    all_df = []
    for fp in files:
        print(f"[INFO] 读取文件: {fp}")
        df = read_one_parsed_file(fp, obs_field=obs_field, time_scale=time_scale)
        if len(df) > 0:
            all_df.append(df)

    if not all_df:
        raise RuntimeError("没有成功读取到任何有效观测数据")

    obs = pd.concat(all_df, ignore_index=True)
    obs = obs.sort_values("obs_time_s").reset_index(drop=True)
    return obs


# =========================
# 历元构造
# =========================
def build_epochs(obs_df, epoch_window_s=1.0, min_sats=4):
    """
    按时间窗口构建历元。
    每个历元内：
    - 只保留每颗卫星最早的一条观测
    - 至少需要 min_sats 颗卫星

    返回：
    epochs = [
        {
            "t0": ...,
            "sat_ids": [...],
            "times": np.array([...]),
            "sat_pos": np.array([[x,y,z], ...])
        },
        ...
    ]
    """
    if len(obs_df) == 0:
        return []

    obs_df = obs_df.sort_values("obs_time_s").reset_index(drop=True)

    epochs = []
    n = len(obs_df)
    i = 0

    while i < n:
        t0 = obs_df.loc[i, "obs_time_s"]
        t1 = t0 + epoch_window_s

        block = obs_df[(obs_df["obs_time_s"] >= t0) & (obs_df["obs_time_s"] < t1)].copy()

        # 每颗卫星仅保留最早到达的一条
        block = block.sort_values("obs_time_s").groupby("sat", as_index=False).first()

        if len(block) >= min_sats:
            sat_ids = block["sat"].astype(int).tolist()
            times = block["obs_time_s"].to_numpy(dtype=float)
            sat_pos = block[["x", "y", "z"]].to_numpy(dtype=float)

            epochs.append({
                "t0": float(t0),
                "sat_ids": sat_ids,
                "times": times,
                "sat_pos": sat_pos
            })

        # 跳到当前窗口末尾之后继续
        j = obs_df["obs_time_s"].searchsorted(t1, side="left")
        if j <= i:
            i += 1
        else:
            i = j

    return epochs


# =========================
# TDOA 构造
# =========================
def build_tdoa_measurements_for_epoch(epoch):
    """
    对单个历元构造 TDOA 测量：
    选最早到达的那颗卫星作为参考星 j，
    对其他卫星 i 构造
        Δd_i = c * (t_i - t_ref)

    返回：
    z : (M,)  测得距离差
    pairs : [(i_idx, ref_idx), ...]
    """
    times = epoch["times"]
    ref_idx = int(np.argmin(times))

    z = []
    pairs = []
    for i in range(len(times)):
        if i == ref_idx:
            continue
        dt = times[i] - times[ref_idx]
        z.append(C * dt)
        pairs.append((i, ref_idx))

    return np.array(z, dtype=float), pairs, ref_idx


def measurement_function(p, sat_pos, pairs):
    """
    h(p): 对所有 pair 计算预测距离差
    """
    h = []
    for i, j in pairs:
        ri = np.linalg.norm(p - sat_pos[i])
        rj = np.linalg.norm(p - sat_pos[j])
        h.append(ri - rj)
    return np.array(h, dtype=float)


def measurement_jacobian(p, sat_pos, pairs):
    """
    H = dh/dp
    对一条测量:
        h = ||p-si|| - ||p-sj||
        dh/dp = (p-si)/||p-si|| - (p-sj)/||p-sj||
    """
    H = []
    for i, j in pairs:
        vi = p - sat_pos[i]
        vj = p - sat_pos[j]
        ri = np.linalg.norm(vi)
        rj = np.linalg.norm(vj)

        # 防止除零
        if ri < 1e-9 or rj < 1e-9:
            raise RuntimeError("接收机位置与卫星位置几乎重合，这显然不现实，数据/初始化有问题。")

        gi = vi / ri
        gj = vj / rj
        H.append(gi - gj)

    return np.array(H, dtype=float)


# =========================
# 初值
# =========================
def initial_guess_from_satellites(sat_pos):
    """
    用卫星位置均值方向，投影到地球表面附近，得到一个粗初值。
    比瞎猜 [0,0,0] 稍微靠谱一点。
    """
    center = np.mean(sat_pos, axis=0)
    norm = np.linalg.norm(center)
    if norm < 1e-9:
        # 实在离谱，就回到北京附近（开个玩笑，不保证你就在北京）
        return lla_to_ecef(39.9, 116.4, 0.0)

    # 卫星均值方向指向天上，接收机大概率在地表同方向附近
    p0 = center / norm * WGS84_A
    return p0


# =========================
# LMS / Gauss-Newton
# =========================
def gauss_newton_tdoa(
    p0,
    sat_pos,
    z_meas,
    pairs,
    max_iter=50,
    tol=1e-4,
    damping=1e-3,
    verbose=False
):
    """
    最小化:
        J(p) = sum_k (h_k(p) - z_k)^2

    返回:
        p_est, success, info
    """
    p = p0.astype(float).copy()
    last_cost = None

    for it in range(max_iter):
        h = measurement_function(p, sat_pos, pairs)
        r = h - z_meas
        H = measurement_jacobian(p, sat_pos, pairs)

        cost = float(r @ r)

        # Gauss-Newton / LM
        A = H.T @ H + damping * np.eye(3)
        b = -H.T @ r

        try:
            dp = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            dp = np.linalg.lstsq(A, b, rcond=None)[0]

        p_new = p + dp

        if verbose:
            print(f"[LMS] iter={it:02d}, cost={cost:.6e}, |dp|={np.linalg.norm(dp):.3f} m")

        if np.linalg.norm(dp) < tol:
            return p_new, True, {"iterations": it + 1, "cost": cost}

        # 如果更差，则加大阻尼；如果更好，则接受
        h_new = measurement_function(p_new, sat_pos, pairs)
        r_new = h_new - z_meas
        cost_new = float(r_new @ r_new)

        if last_cost is None or cost_new <= cost:
            p = p_new
            damping = max(damping * 0.7, 1e-9)
            last_cost = cost_new
        else:
            damping = min(damping * 10.0, 1e9)

    final_r = measurement_function(p, sat_pos, pairs) - z_meas
    final_cost = float(final_r @ final_r)
    return p, False, {"iterations": max_iter, "cost": final_cost}


def estimate_initial_position_from_epochs(epochs, init_epochs_num=1, verbose=False):
    """
    用前若干个有效历元合并成一个大测量集，做初始 LMS 定位
    """
    use_epochs = epochs[:max(1, init_epochs_num)]

    sat_pos_all = []
    z_all = []
    pairs_all = []
    offset = 0

    for ep in use_epochs:
        z, pairs, _ = build_tdoa_measurements_for_epoch(ep)
        sat_pos = ep["sat_pos"]

        sat_pos_all.append(sat_pos)
        for i, j in pairs:
            pairs_all.append((i + offset, j + offset))
        z_all.append(z)

        offset += len(sat_pos)

    sat_pos_all = np.vstack(sat_pos_all)
    z_all = np.concatenate(z_all)

    p0 = initial_guess_from_satellites(sat_pos_all)
    p_est, success, info = gauss_newton_tdoa(
        p0=p0,
        sat_pos=sat_pos_all,
        z_meas=z_all,
        pairs=pairs_all,
        max_iter=80,
        tol=1e-4,
        damping=1e-2,
        verbose=verbose
    )
    return p_est, success, info


# =========================
# EKF
# =========================
def ekf_refine(epochs, x0, P0=None, q_pos=25.0, r_tdoa=3000.0, verbose=False):
    """
    状态: x = [x, y, z]^T
    过程模型: x_k+1 = x_k + w_k
    测量模型: z_k = h(x_k) + v_k

    参数：
    - q_pos: 过程噪声标准差（m），Q = q_pos^2 * I
    - r_tdoa: TDOA测量噪声标准差（m），R = r_tdoa^2 * I

    返回：
    results: 每历元的估计结果列表
    x, P: 最终状态和协方差
    """
    x = x0.astype(float).reshape(3)
    if P0 is None:
        P = np.eye(3) * (10000.0 ** 2)  # 先给大一点，不然卡尔曼会假装自己很懂
    else:
        P = P0.astype(float)

    Q = np.eye(3) * (q_pos ** 2)

    results = []

    for k, ep in enumerate(epochs):
        # 预测
        x_pred = x.copy()
        P_pred = P + Q

        z_meas, pairs, ref_idx = build_tdoa_measurements_for_epoch(ep)
        sat_pos = ep["sat_pos"]

        # 测量预测
        z_pred = measurement_function(x_pred, sat_pos, pairs)
        H = measurement_jacobian(x_pred, sat_pos, pairs)

        m = len(z_meas)
        R = np.eye(m) * (r_tdoa ** 2)

        # 卡尔曼增益
        S = H @ P_pred @ H.T + R
        try:
            K = P_pred @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = P_pred @ H.T @ np.linalg.pinv(S)

        # 更新
        innov = z_meas - z_pred
        x = x_pred + K @ innov
        P = (np.eye(3) - K @ H) @ P_pred

        lat, lon, alt = ecef_to_lla(x[0], x[1], x[2])

        rms_innov = float(np.sqrt(np.mean(innov ** 2))) if len(innov) > 0 else np.nan

        results.append({
            "epoch_idx": k,
            "epoch_time_s": ep["t0"],
            "num_sats": len(ep["sat_ids"]),
            "ref_sat": ep["sat_ids"][ref_idx],
            "x_m": x[0],
            "y_m": x[1],
            "z_m": x[2],
            "lat_deg": lat,
            "lon_deg": lon,
            "alt_m": alt,
            "rms_innov_m": rms_innov
        })

        if verbose:
            print(
                f"[EKF] epoch={k:03d}, sats={len(ep['sat_ids'])}, "
                f"lat={lat:.6f}, lon={lon:.6f}, alt={alt:.2f} m, "
                f"rms_innov={rms_innov:.2f} m"
            )

    return results, x, P


# =========================
# 主函数
# =========================
def main():
    parser = argparse.ArgumentParser(description="Iridium TDOA + LMS + EKF Positioning")
    parser.add_argument(
        "--input",
        type=str,
        default=str(Path(__file__).resolve().parent / "beam_to_sats"),
        help="parsed 文件夹路径"
    )
    parser.add_argument(
        "--obs-field",
        type=str,
        default="int_time",
        choices=["int_time", "rec_ts"],
        help="用于TDOA的时间字段"
    )
    parser.add_argument(
        "--time-scale",
        type=float,
        default=1e-3,
        help="时间字段到秒的缩放系数；若 int_time 单位为毫秒，填 1e-3；若本来就是秒，填 1.0"
    )
    parser.add_argument(
        "--epoch-window",
        type=float,
        default=1.0,
        help="组历元的时间窗口（秒）"
    )
    parser.add_argument(
        "--min-sats",
        type=int,
        default=4,
        help="每个历元至少多少颗卫星"
    )
    parser.add_argument(
        "--init-epochs",
        type=int,
        default=1,
        help="用前多少个历元做LMS初值"
    )
    parser.add_argument(
        "--q-pos",
        type=float,
        default=25.0,
        help="EKF过程噪声标准差（米）"
    )
    parser.add_argument(
        "--r-tdoa",
        type=float,
        default=3000.0,
        help="EKF测量噪声标准差（米）"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parent / "tdoa_ekf_result.csv"),
        help="输出CSV路径"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="打印详细迭代信息"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("Iridium TDOA + LMS + EKF Positioning")
    print("=" * 70)
    print(f"[INFO] 输入目录         : {args.input}")
    print(f"[INFO] 时间字段         : {args.obs_field}")
    print(f"[INFO] 时间缩放到秒      : {args.time_scale}")
    print(f"[INFO] 历元窗口         : {args.epoch_window} s")
    print(f"[INFO] 最小卫星数       : {args.min_sats}")
    print(f"[INFO] 初值历元数       : {args.init_epochs}")
    print(f"[INFO] EKF q_pos        : {args.q_pos} m")
    print(f"[INFO] EKF r_tdoa       : {args.r_tdoa} m")
    print(f"[INFO] 输出文件         : {args.output}")

    # 1) 读取观测
    obs = load_all_observations(
        input_dir=args.input,
        obs_field=args.obs_field,
        time_scale=args.time_scale
    )

    print(f"[INFO] 总观测条数: {len(obs)}")
    print(f"[INFO] 卫星编号数: {obs['sat'].nunique()}")

    # 2) 构造历元
    epochs = build_epochs(
        obs_df=obs,
        epoch_window_s=args.epoch_window,
        min_sats=args.min_sats
    )

    print(f"[INFO] 有效历元数: {len(epochs)}")
    if len(epochs) == 0:
        raise RuntimeError("没有构造出有效历元。请检查时间字段、time-scale、epoch-window 或 min-sats。")

    # 3) LMS 初始定位
    x0, success, info = estimate_initial_position_from_epochs(
        epochs,
        init_epochs_num=args.init_epochs,
        verbose=args.verbose
    )
    lat0, lon0, alt0 = ecef_to_lla(x0[0], x0[1], x0[2])

    print("-" * 70)
    print("[LMS 初始定位结果]")
    print(f"success     : {success}")
    print(f"iterations  : {info['iterations']}")
    print(f"cost        : {info['cost']:.6e}")
    print(f"ECEF (m)    : x={x0[0]:.3f}, y={x0[1]:.3f}, z={x0[2]:.3f}")
    print(f"LLA         : lat={lat0:.8f}, lon={lon0:.8f}, alt={alt0:.3f} m")

    # 4) EKF 细化
    ekf_results, x_final, P_final = ekf_refine(
        epochs=epochs,
        x0=x0,
        P0=np.eye(3) * (5000.0 ** 2),
        q_pos=args.q_pos,
        r_tdoa=args.r_tdoa,
        verbose=args.verbose
    )

    latf, lonf, altf = ecef_to_lla(x_final[0], x_final[1], x_final[2])

    print("-" * 70)
    print("[EKF 最终定位结果]")
    print(f"ECEF (m)    : x={x_final[0]:.3f}, y={x_final[1]:.3f}, z={x_final[2]:.3f}")
    print(f"LLA         : lat={latf:.8f}, lon={lonf:.8f}, alt={altf:.3f} m")
    print(f"Cov diag    : {np.diag(P_final)}")

    # 5) 保存结果
    result_df = pd.DataFrame(ekf_results)
    result_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"[INFO] 已保存历元结果到: {args.output}")

    print("=" * 70)
    print("完成。")


if __name__ == "__main__":
    main()