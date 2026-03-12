import numpy as np

# =========================
# 常数
# =========================
C = 299792458.0          # 光速 m/s
A = 6378137.0            # WGS84 长半轴
E2 = 0.00669437999014    # 第一偏心率平方


# =========================
# 坐标转换
# =========================
def ecef_to_geodetic(x, y, z):
    """
    将ECEF坐标转换为大地坐标
    返回: lat(rad), lon(rad), h(m)
    """
    lon = np.arctan2(y, x)
    p = np.sqrt(x**2 + y**2)
    lat = np.arctan2(z, p)
    h = 0.0

    for _ in range(10):
        sin_lat = np.sin(lat)
        N = A / np.sqrt(1 - E2 * sin_lat**2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - E2 * N / (N + h)))

    return lat, lon, h


def geodetic_to_ecef(lat, lon, h):
    """
    大地坐标 -> ECEF
    lat/lon: rad
    """
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)

    N = A / np.sqrt(1 - E2 * sin_lat**2)

    x = (N + h) * cos_lat * cos_lon
    y = (N + h) * cos_lat * sin_lon
    z = (N * (1 - E2) + h) * sin_lat
    return np.array([x, y, z], dtype=float)


def fix_height(p, target_h=40.0):
    """
    将任意ECEF点投影到固定高度 target_h 的椭球面上
    """
    lat, lon, _ = ecef_to_geodetic(p[0], p[1], p[2])
    return geodetic_to_ecef(lat, lon, target_h)


def enu_rotation_matrix(lat0, lon0):
    """
    ECEF -> ENU 旋转矩阵
    输入 lat0/lon0 为弧度
    """
    slat = np.sin(lat0)
    clat = np.cos(lat0)
    slon = np.sin(lon0)
    clon = np.cos(lon0)

    R = np.array([
        [-slon,           clon,            0.0],
        [-slat * clon, -slat * slon,  clat],
        [ clat * clon,  clat * slon,  slat]
    ], dtype=float)
    return R


def ecef_to_enu(p_ecef, ref_ecef, lat0, lon0):
    """
    ECEF -> ENU
    """
    R = enu_rotation_matrix(lat0, lon0)
    dp = p_ecef - ref_ecef
    return R @ dp


def enu_to_ecef(enu, ref_ecef, lat0, lon0):
    """
    ENU -> ECEF
    """
    R = enu_rotation_matrix(lat0, lon0)
    return ref_ecef + R.T @ enu


# =========================
# 你的 read_data() 直接保留原来的即可
# =========================
def read_data(filename):
    """
    解析数据文件，返回测量列表。
    保持和你原来一致。
    """
    measurements = []
    with open(filename, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        # 第一行编号跳过
        i += 1
        if i >= len(lines):
            break

        # 第一颗卫星
        parts = lines[i].strip().split()
        if len(parts) < 6:
            i += 1
            continue

        t1 = float(parts[1])
        xyz1_str = parts[3]
        pos1_str = parts[4]

        x1, y1, z1 = [float(v) for v in xyz1_str.split(',')]
        sat1_pos = np.array([x1, y1, z1], dtype=float) * 4000.0

        lat1_str, lon1_str = pos1_str.split('/')
        lat1 = float(lat1_str)
        lon1 = float(lon1_str)

        i += 1
        if i >= len(lines):
            break

        # 第二颗卫星
        parts = lines[i].strip().split()
        if len(parts) < 6:
            i += 1
            continue

        t2 = float(parts[1])
        xyz2_str = parts[3]
        pos2_str = parts[4]

        x2, y2, z2 = [float(v) for v in xyz2_str.split(',')]
        sat2_pos = np.array([x2, y2, z2], dtype=float) * 4000.0

        lat2_str, lon2_str = pos2_str.split('/')
        lat2 = float(lat2_str)
        lon2 = float(lon2_str)

        i += 1

        delta_t_ms = t2 - t1
        delta_d = C * delta_t_ms / 1000.0
        time_mid = (t1 + t2) / 2.0

        measurements.append({
            "sat1_pos": sat1_pos,
            "sat2_pos": sat2_pos,
            "delta_d": delta_d,
            "time": time_mid,
            "sat1_lat": lat1,
            "sat1_lon": lon1,
            "sat2_lat": lat2,
            "sat2_lon": lon2,
        })

    measurements.sort(key=lambda m: m["time"])
    return measurements


# =========================
# 工具函数
# =========================
def get_reference_from_measurements(measurements, default_h=40.0):
    """
    用所有卫星经纬度平均值构造参考点（只作为局部ENU原点）
    """
    lats = []
    lons = []
    for m in measurements:
        lats.extend([m["sat1_lat"], m["sat2_lat"]])
        lons.extend([m["sat1_lon"], m["sat2_lon"]])

    avg_lat_deg = np.mean(lats)
    avg_lon_deg = np.mean(lons)

    lat0 = np.radians(avg_lat_deg)
    lon0 = np.radians(avg_lon_deg)
    ref_ecef = geodetic_to_ecef(lat0, lon0, default_h)

    print(f"平均纬度: {avg_lat_deg:.6f}°, 平均经度: {avg_lon_deg:.6f}°")
    print(f"参考点大地坐标: lat={avg_lat_deg:.6f}, lon={avg_lon_deg:.6f}, h={default_h:.3f} m")
    print(f"参考点ECEF: {ref_ecef}")
    print("-" * 60)

    return ref_ecef, lat0, lon0


def state_to_ecef(theta, ref_ecef, lat0, lon0, target_h=40.0):
    """
    theta = [e, n, b]
    先构造ENU点，再转ECEF，最后强制投影到固定高度
    """
    e, n = theta[0], theta[1]
    enu = np.array([e, n, 0.0], dtype=float)
    p_ecef = enu_to_ecef(enu, ref_ecef, lat0, lon0)
    p_ecef = fix_height(p_ecef, target_h)
    return p_ecef


def mad_scale(residuals, eps=1e-6):
    """
    robust尺度估计
    """
    med = np.median(residuals)
    mad = np.median(np.abs(residuals - med))
    sigma = 1.4826 * mad
    return max(sigma, eps)


def cauchy_weights(residuals, c):
    """
    Cauchy权重，不会硬剔除，只会软降权
    """
    u = residuals / c
    w = 1.0 / (1.0 + u**2)
    return np.clip(w, 1e-4, 1.0)


def huber_weights(residuals, c):
    """
    Huber权重
    """
    abs_r = np.abs(residuals)
    w = np.ones_like(residuals)
    mask = abs_r > c
    w[mask] = c / abs_r[mask]
    return np.clip(w, 1e-4, 1.0)


def compute_residuals_and_jacobian_2d_bias(theta, measurements, ref_ecef, lat0, lon0, target_h=40.0):
    """
    theta = [e, n, b]
    测量模型:
        z = ||x-s1|| - ||x-s2|| + b

    返回:
        r: 残差 (z - h)
        J: 对 [e, n, b] 的雅可比
        p_ecef: 当前ECEF位置
    """
    e, n, b = theta
    p_ecef = state_to_ecef(theta, ref_ecef, lat0, lon0, target_h=target_h)

    # 数值近似：当前位置对应局部ENU单位方向映射到ECEF
    de = 1.0
    dn = 1.0
    p_ecef_e = state_to_ecef(np.array([e + de, n, b]), ref_ecef, lat0, lon0, target_h=target_h)
    p_ecef_n = state_to_ecef(np.array([e, n + dn, b]), ref_ecef, lat0, lon0, target_h=target_h)

    dp_de = p_ecef_e - p_ecef
    dp_dn = p_ecef_n - p_ecef

    residuals = []
    J = []

    for m in measurements:
        s1 = m["sat1_pos"]
        s2 = m["sat2_pos"]
        z = m["delta_d"]

        d1 = np.linalg.norm(p_ecef - s1)
        d2 = np.linalg.norm(p_ecef - s2)

        if d1 < 1e-6 or d2 < 1e-6:
            residuals.append(0.0)
            J.append([0.0, 0.0, 1.0])
            continue

        h = d1 - d2 + b
        r = z - h

        grad_xyz = (p_ecef - s1) / d1 - (p_ecef - s2) / d2
        dh_de = grad_xyz @ dp_de
        dh_dn = grad_xyz @ dp_dn

        # r = z - h，所以 dr/dtheta = -dh/dtheta
        J.append([-dh_de, -dh_dn, -1.0])
        residuals.append(r)

    return np.array(residuals, dtype=float), np.array(J, dtype=float), p_ecef


def evaluate_solution(theta, measurements, ref_ecef, lat0, lon0, target_h=40.0):
    """
    返回解的统计量
    """
    r, _, p_ecef = compute_residuals_and_jacobian_2d_bias(
        theta, measurements, ref_ecef, lat0, lon0, target_h=target_h
    )

    lat, lon, h = ecef_to_geodetic(*p_ecef)

    return {
        "ecef": p_ecef,
        "lat_deg": np.degrees(lat),
        "lon_deg": np.degrees(lon),
        "h": h,
        "bias_m": theta[2],
        "res_mean": np.mean(r),
        "res_std": np.std(r),
        "res_median_abs": np.median(np.abs(r)),
        "res_rms": np.sqrt(np.mean(r**2)),
    }


# =========================
# 1) 鲁棒批处理定位（替代你原来的LMS）
# =========================
def robust_batch_positioning(
    measurements,
    initial_lat_deg=None,
    initial_lon_deg=None,
    target_h=40.0,
    max_iter=50,
    tol=1e-3,
    damping=1.0,
    prior_weight=1e-8,
    use_cauchy=True,
):
    """
    二维ENU + 全局偏置b 的鲁棒批处理定位

    参数:
        initial_lat_deg, initial_lon_deg:
            如果你知道接收机大概在哪，可以直接给，比如 39.9, 116.0
            这不是筛数据，是给状态一个合理起点
        prior_weight:
            对初值的软先验强度，越大越不容易乱飞
    """
    ref_ecef, lat0, lon0 = get_reference_from_measurements(measurements, default_h=target_h)

    if initial_lat_deg is None or initial_lon_deg is None:
        # 默认用卫星平均位置作为初始化，再映射到局部ENU原点附近
        init_e = 0.0
        init_n = 0.0
    else:
        init_ecef = geodetic_to_ecef(np.radians(initial_lat_deg), np.radians(initial_lon_deg), target_h)
        init_enu = ecef_to_enu(init_ecef, ref_ecef, lat0, lon0)
        init_e = init_enu[0]
        init_n = init_enu[1]

    theta = np.array([init_e, init_n, 0.0], dtype=float)
    theta_prior = theta.copy()

    print("开始鲁棒批处理定位...")
    print(f"初始局部状态: e={theta[0]:.3f} m, n={theta[1]:.3f} m, b={theta[2]:.3f} m")

    last_cost = None

    for it in range(max_iter):
        r, J, p_ecef = compute_residuals_and_jacobian_2d_bias(
            theta, measurements, ref_ecef, lat0, lon0, target_h=target_h
        )

        sigma = mad_scale(r)
        c = 2.5 * sigma

        if use_cauchy:
            w = cauchy_weights(r, c)
        else:
            w = huber_weights(r, c)

        W = np.diag(w)

        # 软先验，防止解乱飞
        J_prior = np.sqrt(prior_weight) * np.eye(3)
        r_prior = np.sqrt(prior_weight) * (theta_prior - theta)

        J_aug = np.vstack([W @ J, J_prior])
        r_aug = np.concatenate([W @ r, r_prior])

        H = J_aug.T @ J_aug
        g = J_aug.T @ r_aug

        # LM阻尼
        H_lm = H + damping * np.diag(np.maximum(np.diag(H), 1.0))

        try:
            delta = np.linalg.solve(H_lm, g)
        except np.linalg.LinAlgError:
            delta, *_ = np.linalg.lstsq(H_lm, g, rcond=None)

        theta_new = theta + delta

        r_new, _, _ = compute_residuals_and_jacobian_2d_bias(
            theta_new, measurements, ref_ecef, lat0, lon0, target_h=target_h
        )

        sigma_new = mad_scale(r_new)
        if use_cauchy:
            w_new = cauchy_weights(r_new, 2.5 * sigma_new)
        else:
            w_new = huber_weights(r_new, 2.5 * sigma_new)

        cost = np.sum(w * (r ** 2))
        cost_new = np.sum(w_new * (r_new ** 2))

        if (last_cost is None) or (cost_new < cost):
            theta = theta_new
            damping = max(1e-4, damping * 0.7)
            accepted = True
            last_cost = cost_new
        else:
            damping = min(1e6, damping * 2.0)
            accepted = False
            last_cost = cost

        info = evaluate_solution(theta, measurements, ref_ecef, lat0, lon0, target_h=target_h)
        print(
            f"[Batch] iter={it+1:02d}, "
            f"accept={accepted}, "
            f"|delta|={np.linalg.norm(delta):.3f} m, "
            f"sigma={sigma:.3f} m, "
            f"bias={info['bias_m']:.3f} m, "
            f"lat={info['lat_deg']:.6f}, lon={info['lon_deg']:.6f}, "
            f"RMS={info['res_rms']:.3f} m"
        )

        if np.linalg.norm(delta[:2]) < tol and abs(delta[2]) < tol:
            break

    result = evaluate_solution(theta, measurements, ref_ecef, lat0, lon0, target_h=target_h)

    print("\n鲁棒批处理定位结果：")
    print(f"ECEF: {result['ecef']}")
    print(f"lat={result['lat_deg']:.6f}, lon={result['lon_deg']:.6f}, h={result['h']:.3f} m")
    print(f"估计偏置 b = {result['bias_m']:.3f} m")
    print(f"残差均值 = {result['res_mean']:.3f} m")
    print(f"残差标准差 = {result['res_std']:.3f} m")
    print(f"残差中位绝对值 = {result['res_median_abs']:.3f} m")
    print(f"残差RMS = {result['res_rms']:.3f} m")

    return theta, result, (ref_ecef, lat0, lon0)


# =========================
# 2) 鲁棒 IEKF 细化（可选）
# =========================
def robust_iterative_ekf(
    measurements,
    theta0,
    ref_pack,
    target_h=40.0,
    num_passes=5,
    q_pos=50.0,
    q_bias=50.0,
    r_floor=1e6,
):
    """
    对 batch 解做进一步平滑细化
    状态: [e, n, b]
    不删数据，只根据创新自适应放大R

    r_floor:
        测量方差下限（单位 m^2）
        由于你的数据很粗，别设太小
    """
    ref_ecef, lat0, lon0 = ref_pack

    x = theta0.copy()
    P = np.diag([1e8, 1e8, 1e10]).astype(float)
    Q = np.diag([q_pos, q_pos, q_bias]).astype(float)

    print("\n开始鲁棒IEKF细化...")

    for p in range(num_passes):
        print(f"\n===== IEKF pass {p+1}/{num_passes} =====")
        innovations = []

        for i, m in enumerate(measurements):
            # 预测
            x_pred = x.copy()
            P_pred = P + Q

            r_vec, J, p_ecef = compute_residuals_and_jacobian_2d_bias(
                x_pred, [m], ref_ecef, lat0, lon0, target_h=target_h
            )

            innovation = r_vec[0]
            H = J[0].reshape(1, 3)

            innovations.append(innovation)
            sigma = mad_scale(np.array(innovations))
            c = max(2.5 * sigma, 1000.0)

            # 自适应R：创新越大，R越大；但不剔除
            R_adapt = max(r_floor, c**2 * (1.0 + (innovation / c) ** 2))

            S = H @ P_pred @ H.T + R_adapt
            K = P_pred @ H.T / S[0, 0]

            dx = (K.flatten() * innovation)
            x = x_pred + dx
            P = (np.eye(3) - K @ H) @ P_pred

            if i < 10 or (i + 1) % 10 == 0:
                info = evaluate_solution(x, measurements, ref_ecef, lat0, lon0, target_h=target_h)
                print(
                    f"[IEKF] meas={i+1:03d}, "
                    f"innov={innovation:.3f} m, "
                    f"std={np.sqrt(S[0,0]):.3f} m, "
                    f"b={info['bias_m']:.3f} m, "
                    f"lat={info['lat_deg']:.6f}, lon={info['lon_deg']:.6f}"
                )

    result = evaluate_solution(x, measurements, ref_ecef, lat0, lon0, target_h=target_h)

    print("\n鲁棒IEKF最终结果：")
    print(f"ECEF: {result['ecef']}")
    print(f"lat={result['lat_deg']:.6f}, lon={result['lon_deg']:.6f}, h={result['h']:.3f} m")
    print(f"估计偏置 b = {result['bias_m']:.3f} m")
    print(f"残差均值 = {result['res_mean']:.3f} m")
    print(f"残差标准差 = {result['res_std']:.3f} m")
    print(f"残差中位绝对值 = {result['res_median_abs']:.3f} m")
    print(f"残差RMS = {result['res_rms']:.3f} m")

    return x, result


# =========================
# 诊断函数
# =========================
def diagnose_measurements(measurements, show_num=10):
    print("\n=== 测量数据诊断 ===")
    delta_d_values = [m["delta_d"] for m in measurements]

    for i, m in enumerate(measurements[:show_num]):
        print(f"测量 {i+1}: delta_d = {m['delta_d']/1000:.3f} km")

    delta_d_values = np.array(delta_d_values)
    print("\ndelta_d 统计:")
    print(f"  最小值: {np.min(delta_d_values)/1000:.3f} km")
    print(f"  最大值: {np.max(delta_d_values)/1000:.3f} km")
    print(f"  平均值: {np.mean(delta_d_values)/1000:.3f} km")
    print(f"  标准差: {np.std(delta_d_values)/1000:.3f} km")

    earth_radius_km = 6371.0
    too_large = np.sum(np.abs(delta_d_values) / 1000.0 > earth_radius_km)
    print(f"  超过地球半径量级的测量个数: {too_large}")


# =========================
# 主程序示例
# =========================
if __name__ == "__main__":
    filename = "D:\\Code\\Iridium\\Iridium TDOA\\TDOA_pairs_1.parsed"   # 改成你的文件名

    measurements = read_data(filename)
    print(f"读取到 {len(measurements)} 条测量")

    diagnose_measurements(measurements)

    # ----------------------------------
    # 方案1：你知道大概真实区域，就把这个初值给上
    # 这不是筛数据，而是防止全球乱飞
    # ----------------------------------
    init_lat = 39.9
    init_lon = 116.0

    # 先做鲁棒批处理
    theta_batch, result_batch, ref_pack = robust_batch_positioning(
        measurements,
        initial_lat_deg=init_lat,
        initial_lon_deg=init_lon,
        target_h=40.0,
        max_iter=50,
        tol=1e-3,
        damping=10.0,
        prior_weight=1e-10,   # 这个别太大，先小一点
        use_cauchy=True
    )

    # 再做鲁棒IEKF细化
    theta_ekf, result_ekf = robust_iterative_ekf(
        measurements,
        theta0=theta_batch,
        ref_pack=ref_pack,
        target_h=40.0,
        num_passes=5,
        q_pos=10.0,
        q_bias=10.0,
        r_floor=1e8
    )

    # 最后结果
    print("\n" + "=" * 70)
    print("最终输出：")
    print(f"Batch 结果: lat={result_batch['lat_deg']:.6f}, lon={result_batch['lon_deg']:.6f}")
    print(f"IEKF  结果: lat={result_ekf['lat_deg']:.6f}, lon={result_ekf['lon_deg']:.6f}")
    print("=" * 70)