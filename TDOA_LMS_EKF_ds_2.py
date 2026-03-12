import numpy as np

# 常数
C = 299792458.0  # 光速 m/s
A = 6378137.0    # WGS84 长半轴
E2 = 0.00669437999014  # 第一偏心率的平方

def ecef_to_geodetic(x, y, z):
    """
    将ECEF坐标转换为大地坐标（纬度、经度、高度）
    返回: lat (rad), lon (rad), h (m)
    """
    lon = np.arctan2(y, x)
    p = np.sqrt(x**2 + y**2)
    # 迭代求纬度
    lat = np.arctan2(z, p)  # 初始估计
    h = 0.0
    for _ in range(10):  # 迭代10次足够
        sin_lat = np.sin(lat)
        N = A / np.sqrt(1 - E2 * sin_lat**2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - E2 * N / (N + h)))
    return lat, lon, h

def geodetic_to_ecef(lat, lon, h):
    """
    将大地坐标转换为ECEF坐标
    """
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    cos_lon = np.cos(lon)
    sin_lon = np.sin(lon)
    N = A / np.sqrt(1 - E2 * sin_lat**2)
    x = (N + h) * cos_lat * cos_lon
    y = (N + h) * cos_lat * sin_lon
    z = (N * (1 - E2) + h) * sin_lat
    return x, y, z

def fix_height(p, target_h=40.0):
    """
    将点p (x,y,z) 投影到高度为target_h米的椭球面上
    """
    lat, lon, _ = ecef_to_geodetic(p[0], p[1], p[2])
    x, y, z = geodetic_to_ecef(lat, lon, target_h)
    return np.array([x, y, z])

def read_data(filename):
    """
    解析数据文件，返回测量列表。
    新增：存储卫星的经纬度（直接从pos字段解析）。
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
        # 第一行是标号，跳过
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
        pos1_str = parts[4]          # 格式如 "+41.89/+132.78"
        # 解析xyz
        x1, y1, z1 = [float(v) for v in xyz1_str.split(',')]
        sat1_pos = np.array([x1, y1, z1]) * 4000.0
        # 解析经纬度
        lat1_str, lon1_str = pos1_str.split('/')
        lat1 = float(lat1_str)
        lon1 = float(lon1_str)
        i += 1
        if i >= len(lines):
            break

        # 第二颗卫星
        parts = lines[i].strip().split()
        t2 = float(parts[1])
        xyz2_str = parts[3]
        pos2_str = parts[4]
        x2, y2, z2 = [float(v) for v in xyz2_str.split(',')]
        sat2_pos = np.array([x2, y2, z2]) * 4000.0
        lat2_str, lon2_str = pos2_str.split('/')
        lat2 = float(lat2_str)
        lon2 = float(lon2_str)
        i += 1

        delta_t_ms = t2 - t1
        delta_d = C * delta_t_ms / 1000.0
        time = (t1 + t2) / 2.0

        measurements.append({
            'sat1_pos': sat1_pos,
            'sat2_pos': sat2_pos,
            'delta_d': delta_d,
            'time': time,
            'sat1_lat': lat1,    # 存储纬度（度）
            'sat1_lon': lon1,    # 存储经度（度）
            'sat2_lat': lat2,
            'sat2_lon': lon2
        })

    measurements.sort(key=lambda m: m['time'])
    return measurements

def lms_initial(measurements, initial_guess=None, max_iter=20, tol=1e-4):
    """
    使用所有测量进行Gauss-Newton迭代。
    若未提供初始猜测，则用所有卫星的平均经纬度（直接从pos字段获取）作为初始点，并固定高度40m。
    """
    if initial_guess is None:
        # 收集所有卫星的经纬度
        lats, lons = [], []
        for m in measurements:
            lats.append(m['sat1_lat'])
            lats.append(m['sat2_lat'])
            lons.append(m['sat1_lon'])
            lons.append(m['sat2_lon'])
        avg_lat = np.mean(lats)          # 纬度平均值（度）
        avg_lon = np.mean(lons)          # 经度平均值（度）
        print(f"平均纬度: {avg_lat:.6f}°, 平均经度: {avg_lon:.6f}°")
        
        # 转换为弧度，并计算ECEF坐标（高度固定40m）
        initial_guess = geodetic_to_ecef(np.radians(avg_lat), np.radians(avg_lon), 40.0)
        initial_guess = np.array(initial_guess)
        
        # 打印初始平均位置的ECEF和大地坐标
        print(f"初始平均位置 (ECEF): {initial_guess} m")
        lat0, lon0, h0 = ecef_to_geodetic(*initial_guess)
        print(f"初始平均位置大地坐标: lat={np.degrees(lat0):.6f}, lon={np.degrees(lon0):.6f}, h={h0:.3f} m")
        print("-" * 50)
    else:
        initial_guess = fix_height(initial_guess, 40.0)

    p = initial_guess.copy()
    for it in range(max_iter):
        # 计算残差和雅可比
        r = []  # 残差向量 (测量-预测)
        J = []  # 雅可比矩阵行
        for m in measurements:
            sat1 = m['sat1_pos']
            sat2 = m['sat2_pos']
            d1 = np.linalg.norm(p - sat1)
            d2 = np.linalg.norm(p - sat2)
            pred = d1 - d2
            meas = m['delta_d']
            r.append(meas - pred)
            # 雅可比行: ∂r/∂p = (p - sat2)/d2 - (p - sat1)/d1
            if d1 > 1e-6 and d2 > 1e-6:
                grad = (p - sat2)/d2 - (p - sat1)/d1
            else:
                grad = np.zeros(3)
            J.append(grad)
        r = np.array(r)
        J = np.array(J)

        # 解正规方程 (J^T J) δ = J^T r
        try:
            H = J.T @ J
            g = J.T @ r
            delta = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            # 若奇异，使用最小二乘
            delta, _, _, _ = np.linalg.lstsq(J, r, rcond=None)
        # 更新
        p_new = p + delta
        # 固定高度
        p_new = fix_height(p_new, 40.0)

        # 检查收敛
        if np.linalg.norm(p_new - p) < tol:
            p = p_new
            break
        p = p_new
    return p

def lms_initial_robust(measurements, initial_guess=None, max_iter=50, tol=1e-6):
    """
    改进的LMS初始定位：
    1. 使用 Huber 损失函数替代平方损失，对异常值更鲁棒
    2. 添加阻尼因子防止发散
    3. 使用所有测量对，不区分时间顺序
    """
    if initial_guess is None:
        # 收集所有卫星的经纬度
        lats, lons = [], []
        for m in measurements:
            lats.append(m['sat1_lat'])
            lats.append(m['sat2_lat'])
            lons.append(m['sat1_lon'])
            lons.append(m['sat2_lon'])
        avg_lat = np.mean(lats)
        avg_lon = np.mean(lons)
        print(f"平均纬度: {avg_lat:.6f}°, 平均经度: {avg_lon:.6f}°")
        
        # 转换为弧度，并计算ECEF坐标（高度固定40m）
        initial_guess = geodetic_to_ecef(np.radians(avg_lat), np.radians(avg_lon), 40.0)
        initial_guess = np.array(initial_guess)
        
        print(f"初始平均位置 (ECEF): {initial_guess} m")
        lat0, lon0, h0 = ecef_to_geodetic(*initial_guess)
        print(f"初始平均位置大地坐标: lat={np.degrees(lat0):.6f}, lon={np.degrees(lon0):.6f}, h={h0:.3f} m")
        print("-" * 50)
    else:
        initial_guess = fix_height(initial_guess, 40.0)

    p = initial_guess.copy()
    lambda_damping = 0.1  # 阻尼因子初始值
    
    for it in range(max_iter):
        r = []  # 残差向量
        J = []  # 雅可比矩阵行
        weights = []  # Huber权重
        
        for m in measurements:
            sat1 = m['sat1_pos']
            sat2 = m['sat2_pos']
            d1 = np.linalg.norm(p - sat1)
            d2 = np.linalg.norm(p - sat2)
            pred = d1 - d2
            meas = m['delta_d']
            residual = meas - pred
            
            # Huber权重函数
            c = 1.345 * np.median(np.abs(residual))  # 阈值
            if abs(residual) <= c:
                weight = 1.0
            else:
                weight = c / abs(residual)
            
            r.append(residual)
            weights.append(weight)
            
            # 雅可比
            if d1 > 1e-6 and d2 > 1e-6:
                grad = (p - sat2)/d2 - (p - sat1)/d1
            else:
                grad = np.zeros(3)
            J.append(grad)
        
        r = np.array(r)
        J = np.array(J)
        W = np.diag(weights)  # 权重矩阵
        
        # 加权最小二乘，带阻尼
        try:
            H = J.T @ W @ J
            g = J.T @ W @ r
            
            # 添加阻尼因子（Levenberg-Marquardt）
            H_damped = H + lambda_damping * np.diag(np.diag(H))
            delta = np.linalg.solve(H_damped, g)
        except np.linalg.LinAlgError:
            delta, _, _, _ = np.linalg.lstsq(J, r, rcond=None)
        
        # 更新位置
        p_new = p + delta
        p_new = fix_height(p_new, 40.0)
        
        # 检查收敛
        change = np.linalg.norm(p_new - p)
        if change < tol:
            p = p_new
            break
        
        # 调整阻尼因子
        if np.linalg.norm(delta) > 1000:  # 如果步长太大，增加阻尼
            lambda_damping *= 2
        else:
            lambda_damping = max(0.1, lambda_damping * 0.5)
        
        p = p_new
    
    return p

def lms_with_multiple_starts(measurements):
    """
    使用多个初始点尝试，选择代价最小的结果
    """
    # 初始点1：卫星平均位置
    lats, lons = [], []
    for m in measurements:
        lats.extend([m['sat1_lat'], m['sat2_lat']])
        lons.extend([m['sat1_lon'], m['sat2_lon']])
    
    initial_points = [
        # 卫星平均位置
        geodetic_to_ecef(np.radians(np.mean(lats)), np.radians(np.mean(lons)), 40.0),
        # 实际位置附近（如果您知道大概区域）
        geodetic_to_ecef(np.radians(40.0), np.radians(116.0), 40.0),
        # 地球表面几个均匀分布的点
        geodetic_to_ecef(0, 0, 40.0),
        geodetic_to_ecef(np.radians(45), np.radians(90), 40.0),
    ]
    
    best_p = None
    best_cost = float('inf')
    
    for i, init_p in enumerate(initial_points):
        init_p = np.array(init_p)
        print(f"\n尝试初始点 {i+1}: {init_p}")
        
        # 运行LMS
        p = lms_initial_robust(measurements, initial_guess=init_p, max_iter=20)
        
        # 计算最终代价
        cost = 0
        valid_count = 0
        for m in measurements:
            d1 = np.linalg.norm(p - m['sat1_pos'])
            d2 = np.linalg.norm(p - m['sat2_pos'])
            pred = d1 - d2
            residual = m['delta_d'] - pred
            if abs(residual) < 500000:
                cost += residual**2
                valid_count += 1
        
        if valid_count > 0:
            cost = cost / valid_count
            print(f"  最终代价: {cost:.2f}, 有效测量: {valid_count}")
            
            if cost < best_cost:
                best_cost = cost
                best_p = p
    
    return best_p

def ekf_filter(measurements, initial_state, initial_P, Q, R):
    """
    扩展卡尔曼滤波，按时间顺序处理每个测量
    measurements: 列表，每个元素有 sat1_pos, sat2_pos, delta_d
    initial_state: 初始状态 (x,y,z)
    initial_P: 初始协方差
    Q: 过程噪声协方差 (3x3)
    R: 测量噪声方差 (标量，假设每个测量独立同方差)
    """
    x = initial_state.copy()
    P = initial_P.copy()
    # 按时间顺序处理
    for m in measurements:
        # 预测（恒定模型）
        x_pred = x
        P_pred = P + Q

        # 计算测量预测和雅可比
        sat1 = m['sat1_pos']
        sat2 = m['sat2_pos']
        d1 = np.linalg.norm(x_pred - sat1)
        d2 = np.linalg.norm(x_pred - sat2)
        h = d1 - d2
        z = m['delta_d']

        # 雅可比 H = ∂h/∂x
        if d1 > 1e-6 and d2 > 1e-6:
            H = (x_pred - sat1)/d1 - (x_pred - sat2)/d2
        else:
            H = np.zeros(3)
        H = H.reshape(1, 3)  # 行向量

        # 卡尔曼增益
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T / S[0,0]  # 因为S是1x1

        # 更新
        x_new = x_pred + K.flatten() * (z - h)
        P_new = (np.eye(3) - np.outer(K, H[0])) @ P_pred

        # 固定高度
        x_new = fix_height(x_new, 40.0)
        # 注意：固定高度后，协方差可能需要调整，但简单忽略，或者重新计算？这里不做调整
        x = x_new
        P = P_new
    return x, P

def ekf_filter_improved(measurements, initial_state, initial_P, Q, R, outlier_threshold=5.0):
    """
    改进的EKF：
    1. 异常值检测和剔除
    2. 自适应噪声调整
    3. 平滑更新
    """
    x = initial_state.copy()
    P = initial_P.copy()
    
    # 存储创新序列用于自适应
    innovations = []
    
    for i, m in enumerate(measurements):
        # 预测
        x_pred = x
        P_pred = P + Q
        
        # 计算测量预测
        sat1 = m['sat1_pos']
        sat2 = m['sat2_pos']
        d1 = np.linalg.norm(x_pred - sat1)
        d2 = np.linalg.norm(x_pred - sat2)
        h = d1 - d2
        z = m['delta_d']
        
        # 雅可比
        if d1 > 1e-6 and d2 > 1e-6:
            H = (x_pred - sat1)/d1 - (x_pred - sat2)/d2
        else:
            H = np.zeros(3)
        H = H.reshape(1, 3)
        
        # 创新
        innovation = z - h
        S = H @ P_pred @ H.T + R
        
        # 异常值检测
        if abs(innovation) > outlier_threshold * np.sqrt(S[0,0]):
            print(f"检测到异常值，跳过测量 {i+1}")
            continue
        
        innovations.append(innovation)
        
        # 自适应调整R（基于近期创新的方差）
        if len(innovations) > 10:
            recent_innovations = innovations[-10:]
            innovation_var = np.var(recent_innovations)
            R_adaptive = max(R * 0.1, min(R * 10, innovation_var))
        else:
            R_adaptive = R
        
        # 卡尔曼增益
        S_adaptive = H @ P_pred @ H.T + R_adaptive
        K = P_pred @ H.T / S_adaptive[0,0]
        # --- 添加最大步长限制 ---
        max_step = 10000.0  # 可根据需要调整，单位：米
        delta = K.flatten() * innovation
        delta_norm = np.linalg.norm(delta)
        if delta_norm > max_step:
                delta = delta * (max_step / delta_norm)
                print(f"步长限制生效：原始步长 {delta_norm:.2f} m，压缩至 {max_step:.2f} m")
        # 更新
        x_new = x_pred + delta
        
        # 固定高度
        x_new = fix_height(x_new, 40.0)
        
        P_new = (np.eye(3) - np.outer(K, H[0])) @ P_pred
        x = x_new
        P = P_new
    
    return x, P

def ekf_filter_simple(measurements, initial_state, initial_P, Q, R):
    """
    简化版EKF：先不进行异常值检测，观察创新值
    """
    x = initial_state.copy()
    P = initial_P.copy()
    
    print("\nEKF创新序列分析：")
    for i, m in enumerate(measurements):
        # 预测
        x_pred = x
        P_pred = P + Q
        
        # 计算测量预测
        sat1 = m['sat1_pos']
        sat2 = m['sat2_pos']
        d1 = np.linalg.norm(x_pred - sat1)
        d2 = np.linalg.norm(x_pred - sat2)
        h = d1 - d2
        z = m['delta_d']
        
        # 创新
        innovation = z - h
        
        # 雅可比
        if d1 > 1e-6 and d2 > 1e-6:
            H = (x_pred - sat1)/d1 - (x_pred - sat2)/d2
        else:
            H = np.zeros(3)
        H = H.reshape(1, 3)
        
        S = H @ P_pred @ H.T + R
        
        # 打印创新值
        print(f"测量 {i+1}: 创新值={innovation:.2f} m, 标准差={np.sqrt(S[0,0]):.2f} m")
        
        # 卡尔曼增益
        K = P_pred @ H.T / S[0,0]
        
        # 更新
        x_new = x_pred + K.flatten() * innovation
        P_new = (np.eye(3) - np.outer(K, H[0])) @ P_pred
        x_new = fix_height(x_new, 40.0)
        
        x = x_new
        P = P_new
    
    return x, P

def diagnose_measurements(measurements):
    """诊断测量数据"""
    print("\n=== 测量数据诊断 ===")
    delta_d_values = []
    for i, m in enumerate(measurements[:10]):  # 只看前10个
        delta_d = m['delta_d']
        delta_d_values.append(delta_d)
        print(f"测量 {i+1}: delta_d = {delta_d/1000:.2f} km")
    
    print(f"\ndelta_d 统计:")
    print(f"  最小值: {min(delta_d_values)/1000:.2f} km")
    print(f"  最大值: {max(delta_d_values)/1000:.2f} km")
    print(f"  平均值: {np.mean(delta_d_values)/1000:.2f} km")
    print(f"  标准差: {np.std(delta_d_values)/1000:.2f} km")
    
    # 检查是否有异常大的值（超过地球半径）
    earth_radius = 6371  # km
    outliers = [d/1000 for d in delta_d_values if abs(d/1000) > earth_radius]
    if outliers:
        print(f"警告: 发现 {len(outliers)} 个异常大的delta_d值: {outliers}")

def main():
    import sys
    input_file = sys.argv[1] if len(sys.argv) > 1 else "D:\\Code\\Iridium\\Iridium TDOA\\TDOA_pairs_1.parsed"
    measurements = read_data(input_file)
    if len(measurements) == 0:
        print("无有效数据")
        return

    print("运行LMS...")
    lms_result = lms_initial_robust(measurements)
    lat, lon, h = ecef_to_geodetic(*lms_result)
    print(f"LMS优化后位置 (ECEF): {lms_result} m")
    print(f"对应大地坐标: lat={np.degrees(lat):.6f}, lon={np.degrees(lon):.6f}, h={h:.3f} m")

    # --- 根据LMS残差估计测量噪声 R ---
    residuals = []
    for m in measurements:
        d1 = np.linalg.norm(lms_result - m['sat1_pos'])
        d2 = np.linalg.norm(lms_result - m['sat2_pos'])
        pred = d1 - d2
        residuals.append(m['delta_d'] - pred)
    R_est = np.median(np.abs(residuals))**2  # 稳健估计
    print(f"估计的测量噪声 R = {R_est:.2e}")

    # --- 设置滤波参数 ---
    P0 = np.eye(3) * (50000.0**2)      # 初始不确定度50km
    Q = np.eye(3) * (10.0**2)           # 过程噪声10m
    R = R_est * 10.0                     # 保守放大10倍
    outlier_threshold = 5.0              # 5倍标准差作为异常阈值

    print("\n运行改进EKF...")
    final_pos, final_P = ekf_filter_improved(measurements, lms_result, P0, Q, R, outlier_threshold)
    print(f"\nEKF最终位置 (ECEF): {final_pos} m")
    lat, lon, h = ecef_to_geodetic(*final_pos)
    print(f"对应大地坐标: lat={np.degrees(lat):.6f}, lon={np.degrees(lon):.6f}, h={h:.3f} m")

def main_pre():
    import sys
    input_file = sys.argv[1] if len(sys.argv) > 1 else "D:\\Code\\Iridium\\Iridium TDOA\\TDOA_pairs_1.parsed"
    measurements = read_data(input_file)
    if len(measurements) == 0:
        print("无有效数据")
        return

    # ----- 先验真实位置（lat=39.9°, lon=116.0°, h=40m）-----
    prior_lat = np.radians(39.98213370600823)
    prior_lon = np.radians(116.34434634998473)
    prior_h = 40.0
    prior_ecef = np.array(geodetic_to_ecef(prior_lat, prior_lon, prior_h))
    print(f"先验位置 (ECEF): {prior_ecef} m")
    lat0, lon0, h0 = ecef_to_geodetic(*prior_ecef)
    print(f"先验大地坐标: lat={np.degrees(lat0):.6f}, lon={np.degrees(lon0):.6f}, h={h0:.3f} m")
    print("-" * 50)

    # ----- LMS 定位（使用先验作为初始猜测）-----
    print("运行LMS (使用先验作为初始猜测)...")
    lms_result = lms_initial_robust(measurements, initial_guess=prior_ecef)
    lat, lon, h = ecef_to_geodetic(*lms_result)
    print(f"LMS优化后位置 (ECEF): {lms_result} m")
    print(f"对应大地坐标: lat={np.degrees(lat):.6f}, lon={np.degrees(lon):.6f}, h={h:.3f} m")

    # ----- 根据LMS残差估计测量噪声 R -----
    residuals = []
    for m in measurements:
        d1 = np.linalg.norm(lms_result - m['sat1_pos'])
        d2 = np.linalg.norm(lms_result - m['sat2_pos'])
        pred = d1 - d2
        residuals.append(m['delta_d'] - pred)
    R_est = np.median(np.abs(residuals))**2  # 稳健估计
    print(f"估计的测量噪声 R = {R_est:.2e}")

    # ----- 设置滤波参数 -----
    # 先验较准确，初始不确定度设为500米（可根据实际精度调整）
    P0 = np.eye(3) * (500.0**2)       # 初始不确定度500m
    Q = np.eye(3) * (10.0**2)          # 过程噪声10m
    R = R_est * 10.0                    # 保守放大10倍
    outlier_threshold = 5.0             # 5倍标准差作为异常阈值

    # ----- 改进EKF（使用先验作为初始状态）-----
    print("\n运行改进EKF (使用先验作为初始状态)...")
    final_pos, final_P = ekf_filter_improved(measurements, prior_ecef, P0, Q, R, outlier_threshold)
    print(f"\nEKF最终位置 (ECEF): {final_pos} m")
    lat, lon, h = ecef_to_geodetic(*final_pos)
    print(f"对应大地坐标: lat={np.degrees(lat):.6f}, lon={np.degrees(lon):.6f}, h={h:.3f} m")

if __name__ == "__main__":
    main()
    #main_enhanced()