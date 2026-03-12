#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass
from typing import List
import numpy as np
import re

C = 299792458.0  # 光速 m/s

# =========================
# 参数设置
# =========================
FIXED_ALT_M = 40.0          # 接收机固定高度 40 m
LMS_MAX_ITERS = 30
LMS_TOL = 1e-3              # Gauss-Newton 收敛阈值（m）

# EKF 参数（论文未给具体值，这里是工程默认值）
EKF_P0_STD = 1000.0         # 初始位置标准差（m）
EKF_Q_STD = 1.0             # 过程噪声标准差（m）
EKF_R_STD = 5000.0          # 观测噪声标准差（m）


# =========================
# 数据结构
# =========================
@dataclass
class SatRecord:
    t_s: float
    sat: int
    s_ecef_m: np.ndarray
    lat_deg: float
    lon_deg: float
    alt_km: float


@dataclass
class PairMeasurement:
    pair_id: int
    sat1: int
    sat2: int
    t1_s: float
    t2_s: float
    s1_ecef_m: np.ndarray
    s2_ecef_m: np.ndarray
    delta_t_s: float
    delta_d_m: float
    lat1_deg: float
    lon1_deg: float
    lat2_deg: float
    lon2_deg: float


# =========================
# 坐标转换
# =========================
def llh_to_ecef(lat_deg: float, lon_deg: float, h_m: float) -> np.ndarray:
    """
    WGS84: lat, lon, h -> ECEF
    """
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)

    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)

    N = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)

    x = (N + h_m) * cos_lat * cos_lon
    y = (N + h_m) * cos_lat * sin_lon
    z = (N * (1.0 - e2) + h_m) * sin_lat

    return np.array([x, y, z], dtype=float)


def ecef_to_llh(p: np.ndarray):
    """
    ECEF -> WGS84
    返回: lat_deg, lon_deg, h_m
    """
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)

    x, y, z = p
    lon = np.arctan2(y, x)
    r = np.sqrt(x * x + y * y)

    lat = np.arctan2(z, r * (1.0 - e2))
    for _ in range(8):
        sin_lat = np.sin(lat)
        N = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
        h = r / np.cos(lat) - N
        lat = np.arctan2(z, r * (1.0 - e2 * N / (N + h)))

    sin_lat = np.sin(lat)
    N = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    h = r / np.cos(lat) - N

    return float(np.rad2deg(lat)), float(np.rad2deg(lon)), float(h)


def project_to_fixed_altitude(p_ecef: np.ndarray, fixed_alt_m: float = FIXED_ALT_M) -> np.ndarray:
    """
    把当前 ECEF 点投影到固定高度 fixed_alt_m 上
    """
    lat_deg, lon_deg, _ = ecef_to_llh(p_ecef)
    return llh_to_ecef(lat_deg, lon_deg, fixed_alt_m)


# =========================
# 解析函数
# =========================
def parse_xyz_to_m(xyz_str: str) -> np.ndarray:
    """
    xyz 格式示例: -0904,+0977,+1194
    每个单位 = 4 km = 4000 m
    """
    parts = xyz_str.strip().split(",")
    if len(parts) != 3:
        raise ValueError(f"Invalid xyz format: {xyz_str}")

    x = int(parts[0])
    y = int(parts[1])
    z = int(parts[2])

    return np.array([x, y, z], dtype=float) * 4000.0


def parse_pos_lat_lon(pos_str: str):
    """
    pos 格式是 lat/lon
    例如: +41.89/+132.78 -> 纬度 41.89, 经度 132.78
    """
    parts = pos_str.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid pos format: {pos_str}")

    lat_deg = float(parts[0])
    lon_deg = float(parts[1])
    return lat_deg, lon_deg


def parse_sat_line(line: str) -> SatRecord:
    """
    支持 tab 分隔或多空格分隔
    格式:
    rec_ts int_time sat xyz pos alt
    """
    line = line.strip()

    parts = line.split("\t")
    if len(parts) < 6:
        parts = re.split(r"\s+", line)

    if len(parts) < 6:
        raise ValueError(f"Malformed satellite line: {line}")

    rec_ts = parts[0].strip()   # 不用
    int_time_ms = float(parts[1].strip())
    sat = int(parts[2].strip())
    xyz_str = parts[3].strip()
    pos_str = parts[4].strip()
    alt_km = float(parts[5].strip())

    s_ecef_m = parse_xyz_to_m(xyz_str)
    lat_deg, lon_deg = parse_pos_lat_lon(pos_str)
    t_s = int_time_ms * 1e-3  # ms -> s

    return SatRecord(
        t_s=t_s,
        sat=sat,
        s_ecef_m=s_ecef_m,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        alt_km=alt_km
    )


def parse_pair_file(filepath: str) -> List[PairMeasurement]:
    """
    pair 文件格式：
    第1行: pair编号
    第2行: 卫星1
    第3行: 卫星2

    文件里可能夹表头:
    rec_ts    int_time    sat    xyz    pos    alt
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        raw_lines = [ln.strip() for ln in f if ln.strip()]

    pairs: List[PairMeasurement] = []
    i = 0
    n = len(raw_lines)

    while i < n:
        line = raw_lines[i]

        # 跳过表头
        if line.startswith("rec_ts"):
            i += 1
            continue

        # 只接受纯数字行为 pair_id
        if not re.fullmatch(r"\d+", line):
            print(f"[!] Skip unexpected line {i+1}: {line}")
            i += 1
            continue

        pair_id = int(line)

        if i + 2 >= n:
            print(f"[!] Incomplete pair near line {i+1}")
            break

        line1 = raw_lines[i + 1]
        line2 = raw_lines[i + 2]

        if line1.startswith("rec_ts") or line2.startswith("rec_ts"):
            print(f"[!] Header inside pair block near line {i+1}, skip pair_id={pair_id}")
            i += 1
            continue

        try:
            sat1 = parse_sat_line(line1)
            sat2 = parse_sat_line(line2)

            delta_t_s = sat1.t_s - sat2.t_s
            delta_d_m = C * delta_t_s

            pairs.append(
                PairMeasurement(
                    pair_id=pair_id,
                    sat1=sat1.sat,
                    sat2=sat2.sat,
                    t1_s=sat1.t_s,
                    t2_s=sat2.t_s,
                    s1_ecef_m=sat1.s_ecef_m,
                    s2_ecef_m=sat2.s_ecef_m,
                    delta_t_s=delta_t_s,
                    delta_d_m=delta_d_m,
                    lat1_deg=sat1.lat_deg,
                    lon1_deg=sat1.lon_deg,
                    lat2_deg=sat2.lat_deg,
                    lon2_deg=sat2.lon_deg,
                )
            )
            i += 3

        except Exception as e:
            print(f"[!] Error parsing pair_id={pair_id} near line {i+1}: {e}")
            i += 3

    return pairs


# =========================
# 初始值
# =========================
def circular_mean_deg(angles_deg: List[float]) -> float:
    """
    处理经度平均时的 180° 跳变问题
    """
    ang = np.deg2rad(np.array(angles_deg, dtype=float))
    s = np.mean(np.sin(ang))
    c = np.mean(np.cos(ang))
    return float(np.rad2deg(np.arctan2(s, c)))


def estimate_initial_guess_from_sat_mean(
    pairs: List[PairMeasurement],
    fixed_alt_m: float = FIXED_ALT_M
) -> np.ndarray:
    """
    初始位置 = 所有卫星 lat/lon 的平均值，再转 ECEF
    """
    all_lats = []
    all_lons = []

    for p in pairs:
        all_lats.extend([p.lat1_deg, p.lat2_deg])
        all_lons.extend([p.lon1_deg, p.lon2_deg])

    mean_lat = float(np.mean(all_lats))
    mean_lon = circular_mean_deg(all_lons)

    x0 = llh_to_ecef(mean_lat, mean_lon, fixed_alt_m)

    print(f"[+] Initial guess from mean satellite positions:")
    print(f"    mean_lat = {mean_lat:.6f} deg")
    print(f"    mean_lon = {mean_lon:.6f} deg")
    print(f"    fixed_h  = {fixed_alt_m:.2f} m")

    return x0


# =========================
# TDOA模型
# =========================
def tdoa_pred_and_jacobian(x_ecef: np.ndarray, s1_ecef: np.ndarray, s2_ecef: np.ndarray):
    """
    h(x) = ||x-s1|| - ||x-s2||
    H = dh/dx
    """
    r1 = np.linalg.norm(x_ecef - s1_ecef)
    r2 = np.linalg.norm(x_ecef - s2_ecef)

    if r1 < 1e-9 or r2 < 1e-9:
        return 0.0, np.zeros((1, 3))

    h = r1 - r2
    H = ((x_ecef - s1_ecef) / r1 - (x_ecef - s2_ecef) / r2).reshape(1, 3)
    return h, H


# =========================
# LMS + Gauss-Newton
# =========================
def lms_gauss_newton_fixed_alt(
    pairs: List[PairMeasurement],
    x0_ecef: np.ndarray,
    max_iters: int = LMS_MAX_ITERS,
    tol: float = LMS_TOL,
    fixed_alt_m: float = FIXED_ALT_M
) -> np.ndarray:
    """
    全局 LMS / Gauss-Newton
    每次迭代后把解投影回 h=40m
    """
    x = x0_ecef.astype(float).copy()

    for it in range(max_iters):
        residuals = []
        jacobians = []

        for p in pairs:
            h, H = tdoa_pred_and_jacobian(x, p.s1_ecef_m, p.s2_ecef_m)
            r = h - p.delta_d_m
            residuals.append(r)
            jacobians.append(H.reshape(3))

        rvec = np.array(residuals, dtype=float).reshape(-1, 1)
        Jmat = np.array(jacobians, dtype=float)

        dx, *_ = np.linalg.lstsq(Jmat, -rvec, rcond=None)
        dx = dx.flatten()

        x = x + dx
        x = project_to_fixed_altitude(x, fixed_alt_m)

        print(f"[LMS] iter={it+1:02d}, |dx|={np.linalg.norm(dx):.3f} m")

        if np.linalg.norm(dx) < tol:
            print(f"[LMS] Converged at iteration {it+1}")
            break

    return x


# =========================
# EKF
# =========================
def ekf_refine_fixed_alt(
    pairs: List[PairMeasurement],
    x_init_ecef: np.ndarray,
    fixed_alt_m: float = FIXED_ALT_M,
    P0: np.ndarray = None,
    Q: np.ndarray = None,
    R_scalar: float = None
):
    """
    EKF:
    x_k = [x, y, z]^T
    x_{k+1} = x_k + w_k
    z_k = ||x-s1|| - ||x-s2|| + v_k

    每次更新后把状态投影回固定高度 40m
    """
    x = x_init_ecef.reshape(3, 1).astype(float)

    if P0 is None:
        P = np.eye(3) * (EKF_P0_STD ** 2)
    else:
        P = P0.astype(float).copy()

    if Q is None:
        Q = np.eye(3) * (EKF_Q_STD ** 2)

    if R_scalar is None:
        R_scalar = EKF_R_STD ** 2

    I = np.eye(3)
    traj = []

    for k, p in enumerate(pairs, start=1):
        # Prediction
        x_pred = x
        P_pred = P + Q

        # Measurement
        z = np.array([[p.delta_d_m]], dtype=float)

        h_val, H = tdoa_pred_and_jacobian(
            x_pred.flatten(),
            p.s1_ecef_m,
            p.s2_ecef_m
        )
        z_pred = np.array([[h_val]], dtype=float)

        R = np.array([[R_scalar]], dtype=float)
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)

        innovation = z - z_pred
        x_upd = x_pred + K @ innovation
        P_upd = (I - K @ H) @ P_pred

        # 投影回固定高度
        x_proj = project_to_fixed_altitude(x_upd.flatten(), fixed_alt_m).reshape(3, 1)

        x = x_proj
        P = P_upd
        traj.append(x.flatten())

        if k <= 5 or k == len(pairs):
            print(
                f"[EKF] k={k:03d}, pair=({p.sat1},{p.sat2}), "
                f"innovation={innovation.item():.3f} m"
            )

    return x.flatten(), P, np.array(traj)


# =========================
# 主流程
# =========================
def run(pair_file: str):
    print(f"[+] Loading pair file: {pair_file}")
    pairs = parse_pair_file(pair_file)
    print(f"[+] total parsed pairs = {len(pairs)}")

    if len(pairs) < 3:
        raise RuntimeError("Too few pairs for LMS positioning.")

    # 初始值
    x0 = estimate_initial_guess_from_sat_mean(pairs, FIXED_ALT_M)

    # LMS
    print("\n===== Step 1: LMS + fixed altitude =====")
    x_lms = lms_gauss_newton_fixed_alt(
        pairs=pairs,
        x0_ecef=x0,
        max_iters=LMS_MAX_ITERS,
        tol=LMS_TOL,
        fixed_alt_m=FIXED_ALT_M
    )

    lat_lms, lon_lms, h_lms = ecef_to_llh(x_lms)
    print("\n[LMS result]")
    print(f"ECEF xyz (m): x={x_lms[0]:.3f}, y={x_lms[1]:.3f}, z={x_lms[2]:.3f}")
    print(f"LLH        : lat={lat_lms:.6f} deg, lon={lon_lms:.6f} deg, h={h_lms:.3f} m")

    # EKF
    print("\n===== Step 2: EKF + fixed altitude =====")
    x_ekf, P_ekf, traj = ekf_refine_fixed_alt(
        pairs=pairs,
        x_init_ecef=x_lms,
        fixed_alt_m=FIXED_ALT_M,
        P0=np.eye(3) * (EKF_P0_STD ** 2),
        Q=np.eye(3) * (EKF_Q_STD ** 2),
        R_scalar=(EKF_R_STD ** 2)
    )

    lat_ekf, lon_ekf, h_ekf = ecef_to_llh(x_ekf)
    print("\n[EKF result]")
    print(f"ECEF xyz (m): x={x_ekf[0]:.3f}, y={x_ekf[1]:.3f}, z={x_ekf[2]:.3f}")
    print(f"LLH        : lat={lat_ekf:.6f} deg, lon={lon_ekf:.6f} deg, h={h_ekf:.3f} m")

    print("\n[Final covariance diag]")
    print(np.diag(P_ekf))

    return x_lms, x_ekf, traj


if __name__ == "__main__":
    pair_file = r"D:\Code\Iridium\Iridium TDOA\TDOA_pairs_2.parsed"
    run(pair_file)