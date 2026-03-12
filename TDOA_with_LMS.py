#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "beam_to_sats")

C = 299792458.0  # 光速 m/s


@dataclass
class IraSvMsg:
    t_rx: float          # receive time in seconds (epoch)
    sat: int
    s_ecef_m: np.ndarray # satellite position ECEF (m)
    alt_km: float


def parse_xyz_field(xyz_str: str) -> np.ndarray:
    """
    解析 xyz 字段，例如:
    -0311,+1209,+1280
    每个单位代表 4 km
    """
    parts = xyz_str.strip().split(",")
    if len(parts) != 3:
        raise ValueError(f"Invalid xyz field: {xyz_str}")

    x = int(parts[0])
    y = int(parts[1])
    z = int(parts[2])

    # 每单位 = 4 km = 4000 m
    return np.array([x, y, z], dtype=float) * 4000.0


def parse_parsed_file(path: str) -> List[IraSvMsg]:
    """
    解析新格式文件：
    rec_ts    int_time    sat    xyz    pos    alt
    p-1769501269    000000940.8243    005    -0311,+1209,+1280    +45.72/+104.43    796
    """
    msgs: List[IraSvMsg] = []
    full_path = os.path.join(INPUT_DIR, path)

    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    for line_num, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        # 跳过表头
        if line.startswith("rec_ts"):
            continue

        parts = line.split("\t")
        if len(parts) < 6:
            # 防止有格式不完整的行
            print(f"[!] Skip malformed line {line_num + 1} in {path}: {line}")
            continue

        rec_ts_str = parts[0].strip()     # p-1769501269
        int_time_str = parts[1].strip()   # 000000940.8243
        sat_str = parts[2].strip()        # 005
        xyz_str = parts[3].strip()        # -0311,+1209,+1280
        # parts[4] = pos, 这里暂时不用
        alt_str = parts[5].strip()        # 796

        try:
            if not rec_ts_str.startswith("p-"):
                print(f"[!] Skip invalid rec_ts line {line_num + 1} in {path}: {line}")
                continue

            prefix = float(rec_ts_str[2:])     # 去掉 p-
            ms = float(int_time_str)
            t_rx = prefix + ms * 1e-3

            sat = int(sat_str)
            s_ecef_m = parse_xyz_field(xyz_str)
            alt_km = float(alt_str)

            msgs.append(IraSvMsg(
                t_rx=t_rx,
                sat=sat,
                s_ecef_m=s_ecef_m,
                alt_km=alt_km
            ))

        except Exception as e:
            print(f"[!] Error parsing line {line_num + 1} in {path}: {e}")
            print(f"    line = {line}")
            continue

    msgs.sort(key=lambda x: x.t_rx)
    return msgs


def build_time_windows(msgs: List[IraSvMsg], window_s: float) -> List[List[IraSvMsg]]:
    """
    按时间窗分组。
    注意：每个文件单独分窗，不跨文件分窗。
    """
    if not msgs:
        return []

    windows: List[List[IraSvMsg]] = []
    i = 0
    n = len(msgs)

    while i < n:
        t0 = msgs[i].t_rx
        t1 = t0 + window_s
        bucket: List[IraSvMsg] = []

        while i < n and msgs[i].t_rx < t1:
            bucket.append(msgs[i])
            i += 1

        # 同一时间窗内，同一颗卫星只保留最早的一条
        by_sat = {}
        for m in bucket:
            if m.sat not in by_sat:
                by_sat[m.sat] = m

        w = list(by_sat.values())

        # 至少2颗卫星才能构成pair
        if len(w) >= 2:
            windows.append(sorted(w, key=lambda x: x.t_rx))

    return windows


def make_pairs(windows: List[List[IraSvMsg]]) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """
    构造 TDOA pairs:
    (s_i, s_j, delta_d_meas)

    其中：
    delta_t = t_i - t_j
    delta_d = c * delta_t
    """
    pairs = []
    for w in windows:
        for a in range(len(w)):
            for b in range(a + 1, len(w)):
                i = w[a]
                j = w[b]
                delta_t = i.t_rx - j.t_rx
                delta_d = C * delta_t
                pairs.append((i.s_ecef_m, j.s_ecef_m, delta_d))
    return pairs


def residual_and_jacobian(p: np.ndarray, s_i: np.ndarray, s_j: np.ndarray, delta_d_meas: float):
    """
    论文中的模型：
      Δd_pred(p) = ||p - s_i|| - ||p - s_j||
      r(p) = Δd_pred(p) - Δd_meas
    """
    ri = np.linalg.norm(p - s_i)
    rj = np.linalg.norm(p - s_j)

    if ri < 1e-9 or rj < 1e-9:
        return 0.0, np.zeros(3)

    delta_d_pred = ri - rj
    r = delta_d_pred - delta_d_meas

    Ji = (p - s_i) / ri
    Jj = (p - s_j) / rj
    J = Ji - Jj

    return r, J


def gauss_newton_lms(pairs, p0: np.ndarray, iters: int = 30) -> np.ndarray:
    """
    用 Gauss-Newton 最小化：
    J(p) = sum_k (Δd_pred_k - Δd_meas_k)^2
    """
    p = p0.astype(float).copy()

    for iter_idx in range(iters):
        rs = []
        Js = []

        for s_i, s_j, delta_d_meas in pairs:
            r, J = residual_and_jacobian(p, s_i, s_j, delta_d_meas)
            rs.append(r)
            Js.append(J)

        if len(rs) == 0:
            raise RuntimeError("No residuals available. Cannot run Gauss-Newton.")

        rvec = np.array(rs, dtype=float)
        Jmat = np.stack(Js, axis=0)

        dp, *_ = np.linalg.lstsq(Jmat, -rvec, rcond=None)
        p = p + dp

        if np.linalg.norm(dp) < 1e-3:
            print(f"[+] Gauss-Newton converged at iteration {iter_idx + 1}")
            break

    return p


def ecef_to_llh(p: np.ndarray):
    """
    ECEF (m) -> WGS84 经纬高
    """
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2 - f)

    x, y, z = p
    lon = np.arctan2(y, x)
    r = np.sqrt(x * x + y * y)

    lat = np.arctan2(z, r * (1 - e2))
    for _ in range(8):
        sin_lat = np.sin(lat)
        N = a / np.sqrt(1 - e2 * sin_lat * sin_lat)
        h = r / np.cos(lat) - N
        lat = np.arctan2(z, r * (1 - e2 * N / (N + h)))

    sin_lat = np.sin(lat)
    N = a / np.sqrt(1 - e2 * sin_lat * sin_lat)
    h = r / np.cos(lat) - N

    return float(np.degrees(lat)), float(np.degrees(lon)), float(h)


def estimate_initial_guess() -> np.ndarray:
    """
    论文没有给初值来源。
    这里默认给地表附近一个点。
    """
    return np.array([0.0, 0.0, 6371000.0], dtype=float)


def extract_pairs_from_one_file(fp: str, window_s: float):
    msgs = parse_parsed_file(fp)
    windows = build_time_windows(msgs, window_s=window_s)
    pairs = make_pairs(windows)
    print(f"[+] {fp}: SV_msgs={len(msgs)}, windows={len(windows)}, pairs={len(pairs)}")
    return pairs


def run(files: List[str], window_s: float = 5.0):
    # 每个文件独立提取 pairs，再合并
    all_pairs = []
    for fp in files:
        all_pairs.extend(extract_pairs_from_one_file(fp, window_s=window_s))

    print(f"[+] total pairs (merged after per-file extraction) = {len(all_pairs)}")

    if len(all_pairs) < 3:
        raise RuntimeError("Too few TDOA pairs to solve for 3D position robustly.")

    p0 = estimate_initial_guess()
    p_est = gauss_newton_lms(all_pairs, p0=p0, iters=30)

    lat, lon, h = ecef_to_llh(p_est)
    print("\n===== TDOA with LMS (Gauss–Newton) estimate =====")
    print(f"ECEF (m): x={p_est[0]:.3f}, y={p_est[1]:.3f}, z={p_est[2]:.3f}")
    print(f"LLH: lat={lat:.6f} deg, lon={lon:.6f} deg, h={h:.2f} m")


if __name__ == "__main__":

    # 自动读取 beam_to_sats 文件夹中的所有 parsed 文件
    files = [
        f for f in os.listdir(INPUT_DIR)
        if f.endswith(".parsed") or f.endswith(".txt")
    ]

    files.sort()

    print(f"[+] Found {len(files)} input files:")
    for f in files:
        print("   ", f)

    run(files, window_s=5.0)