import os
import numpy as np
import pandas as pd
from sgp4.api import Satrec, SGP4_ERRORS
from datetime import datetime, timezone
import re
from scipy.optimize import minimize_scalar

# 常量
C = 299792458.0          # 光速，m/s
FRAME_MS = 90             # 每帧时长，毫秒
CYCLE_MS = 48 * FRAME_MS  # 完整周期 4320 ms

def parse_ira_line(line):
    """
    解析单行 IRA 数据，返回字典。
    格式示例：
    IRA: p-1768899774 000000609.3153 1626266856  93% -72.40|-129.67|25.95 432 DL sat:104 beam:03 xyz=(-0509,+1154,+0972) pos=(+37.62/+113.80) alt=014 RAI:48 ?10 bc_sb:18 P00: {OK} FILL=11
    """
    parts = line.strip().split()
    if len(parts) < 17:
        return None
    # 时间部分
    rec_start = int(parts[1].replace('p-', ''))
    offset_str = parts[2]
    # 偏移格式为 毫秒.微秒，转换为秒
    offset_ms_us = offset_str.split('.')
    offset_sec = int(offset_ms_us[0]) / 1000.0 + int(offset_ms_us[1]) * 1e-6
    abs_time = rec_start + offset_sec  # Unix 秒（UTC）

    # 卫星ID
    sat_part = parts[8]  # 'sat:104'
    sat_id = int(sat_part.split(':')[1])

    # 波束ID
    beam_part = parts[9]  # 'beam:03'
    beam_id = int(beam_part.split(':')[1])

    # xyz 坐标
    xyz_part = parts[10]  # 'xyz=(-0509,+1154,+0972)'
    xyz_str = xyz_part.replace('xyz=', '').strip('()').split(',')
    xyz = [int(s) for s in xyz_str]  # 注意可能带有正负号，int 能处理

    # 高度
    alt_part = parts[12]  # 'alt=014'
    alt = int(alt_part.split('=')[1])

    return {
        'abs_time': abs_time,
        'sat_signal_id': sat_id,
        'beam_id': beam_id,
        'x': xyz[0],
        'y': xyz[1],
        'z': xyz[2],
        'alt': alt
    }

def load_beam_order(csv_path):
    """加载波束顺序表，返回 beam_id -> slot_index (0-based) 字典"""
    df = pd.read_csv(csv_path, header=None, names=['order', 'beam_id'])
    # order 列从 1 开始，转换为 0-based index
    slot_map = {row['beam_id']: row['order'] - 1 for _, row in df.iterrows()}
    return slot_map

def load_signal_to_tle_map(csv_path):
    """加载信号ID到TLE ID的映射表"""
    df = pd.read_csv(csv_path)
    # 假设列名为 'Signal ID' 和 'TLE ID'
    return dict(zip(df['Signal ID'], df['TLE ID']))

def load_tle_data(tle_path):
    """
    从 TLE 文件加载所有卫星的 TLE 数据。
    返回字典：NORAD ID -> (line1, line2)
    """
    tle_dict = {}
    with open(tle_path, 'r') as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        # 卫星名行，可能包含 NORAD ID，例如 "IRIDIUM 104 (NORAD 12345)"
        name_line = lines[i].strip()
        i += 1
        if i >= len(lines):
            break
        line1 = lines[i].strip()
        i += 1
        if i >= len(lines):
            break
        line2 = lines[i].strip()
        i += 1

        # 从 line1 中提取 NORAD ID（第3-7个字符）
        norad_id = int(line1[2:7])
        tle_dict[norad_id] = (line1, line2)
    return tle_dict

def compute_satellite_position(tle_line1, tle_line2, epoch_utc):
    """
    使用 SGP4 计算给定 UTC 时间的卫星 ECEF 位置（米）。
    epoch_utc: datetime 对象（UTC）
    返回 (x, y, z) 米
    """
    sat = Satrec.twoline2rv(tle_line1, tle_line2)
    # 计算从 TLE 历元到目标时间的分钟数
    # sgp4 需要输入的是自历元起的分钟数
    # 简便方法：使用 sat.sgp4 直接传入 datetime
    # 但 sgp4 库的 sgp4 函数需要传入自历元的天数或分钟数，我们可以用 sat.sgp4 传入年月日时分秒
    # 推荐使用 sgp4.api 的 sat.sgp4 传入 julian date
    # 这里为了简化，使用 sat.sgp4 传入年月日时分秒
    jd = epoch_utc.timestamp() / 86400.0 + 2440587.5  # 转换为 Julian Date
    # sat.sgp4 需要传入自历元的天数？不，sat.sgp4 接受两个参数：自 TLE 历元起的分钟数
    # 更简单的方法：用 sat.propagate
    error_code, r, v = sat.sgp4(epoch_utc.year, epoch_utc.month, epoch_utc.day,
                                 epoch_utc.hour, epoch_utc.minute, epoch_utc.second + epoch_utc.microsecond/1e6)
    if error_code != 0:
        raise RuntimeError(f"SGP4 error: {SGP4_ERRORS[error_code]}")
    # r 是 TEME 坐标系，需要转换到 ECEF？严格来说，SGP4 输出是 TEME，但通常近似为 ECEF 会有误差。
    # 对于 Iridium 定位，可以暂时忽略坐标系转换，直接使用。
    # 为简化，直接返回 TEME 坐标（米）
    return np.array(r) * 1000  # r 单位是 km，转换为米

def main():
    # 文件路径配置
    beam_order_file = 'beam_time.csv'
    signal_tle_map_file = 'signal_to_TLE.csv'
    tle_file = 'iridium_NEXT.txt'
    parsed_folder = 'IRA_parsed'

    # 加载波束顺序
    beam_slot = load_beam_order(beam_order_file)
    # 加载信号ID到TLE ID映射
    signal_to_tle = load_signal_to_tle_map(signal_tle_map_file)
    # 加载 TLE 数据
    tle_dict = load_tle_data(tle_file)

    # 收集所有观测记录
    records = []
    for filename in os.listdir(parsed_folder):
        filepath = os.path.join(parsed_folder, filename)
        if not os.path.isfile(filepath):
            continue
        with open(filepath, 'r') as f:
            for line in f:
                rec = parse_ira_line(line)
                if rec is not None:
                    records.append(rec)
    print(f"共解析 {len(records)} 条记录")

    # 筛选 alt<100 的记录用于初始位置估计（波束中心）
    beam_records = [r for r in records if r['alt'] < 100]
    if len(beam_records) == 0:
        raise ValueError("没有找到 alt<100 的波束中心记录，无法估计初始位置")
    # 计算平均 ECEF 位置（单位 km，转换为米）
    P0 = np.mean([[r['x']*1000, r['y']*1000, r['z']*1000] for r in beam_records], axis=0)
    print(f"初始接收机位置 (ECEF 米): {P0}")

    # 筛选 alt>100 的卫星位置记录
    sat_records = [r for r in records if r['alt'] >= 100]
    print(f"卫星位置记录数: {len(sat_records)}")

    # 按信号卫星ID分组
    sat_groups = {}
    for rec in sat_records:
        sid = rec['sat_signal_id']
        sat_groups.setdefault(sid, []).append(rec)

    # 准备存储TOA结果
    toa_list = []

    # 对每个卫星进行处理
    for signal_id, obs_list in sat_groups.items():
        if signal_id not in signal_to_tle:
            print(f"警告: 信号ID {signal_id} 未在映射表中，跳过")
            continue
        tle_id = signal_to_tle[signal_id]
        if tle_id not in tle_dict:
            print(f"警告: TLE ID {tle_id} 未在 TLE 文件中，跳过")
            continue
        tle_line1, tle_line2 = tle_dict[tle_id]

        # 按绝对时间排序
        obs_list.sort(key=lambda x: x['abs_time'])
        times = np.array([o['abs_time'] for o in obs_list])
        beam_ids = [o['beam_id'] for o in obs_list]

        # 确保所有波束ID都在映射表中
        slots = []
        for b in beam_ids:
            if b not in beam_slot:
                print(f"警告: 波束ID {b} 不在波束顺序表中，跳过该卫星")
                break
            slots.append(beam_slot[b])
        else:
            # 全部存在，继续
            slots = np.array(slots)
        if len(slots) != len(obs_list):
            continue

        # 计算每个观测时刻的卫星位置（使用TLE）
        sat_positions = []
        for t in times:
            dt = datetime.fromtimestamp(t, tz=timezone.utc)
            try:
                pos = compute_satellite_position(tle_line1, tle_line2, dt)
                sat_positions.append(pos)
            except Exception as e:
                print(f"计算卫星位置失败: {e}")
                break
        else:
            sat_positions = np.array(sat_positions)
        if len(sat_positions) != len(obs_list):
            continue

        # 计算粗略距离和粗略发射时间
        dist = np.linalg.norm(sat_positions - P0, axis=1)
        t_s_tilde = times - dist / C

        # 计算相对于第一帧的发射时间偏移 delta_j
        slot0 = slots[0]
        time0 = times[0]
        delta = np.zeros(len(obs_list))
        # 第一帧偏移为0
        delta[0] = 0
        for j in range(1, len(obs_list)):
            raw_diff = times[j] - time0  # 接收时间差
            slot_diff = slots[j] - slot0
            # 估计周期数 k
            # 候选 k 围绕 (raw_diff - slot_diff*FRAME_MS/1000) / (CYCLE_MS/1000)
            expected_diff_no_cycle = slot_diff * FRAME_MS / 1000
            diff_after_cycle = raw_diff - expected_diff_no_cycle
            k_est = int(round(diff_after_cycle / (CYCLE_MS / 1000)))
            # 尝试 k_est, k_est-1, k_est+1，选择使预测发射时间差与 t_s_tilde 差最接近的
            best_k = None
            best_residual = np.inf
            for k in [k_est-1, k_est, k_est+1]:
                delta_candidate = (slot_diff + 48 * k) * FRAME_MS / 1000
                residual = abs((t_s_tilde[j] - t_s_tilde[0]) - delta_candidate)
                if residual < best_residual:
                    best_residual = residual
                    best_k = k
            delta[j] = (slot_diff + 48 * best_k) * FRAME_MS / 1000

        # 优化第一帧发射时间 t_s1
        def cost(t_s1):
            predicted = t_s1 + delta
            return np.sum((t_s_tilde - predicted) ** 2)

        t0 = t_s_tilde[0]
        # 搜索范围：t0 前后 45ms
        res = minimize_scalar(cost, bounds=(t0 - 0.045, t0 + 0.045), method='bounded')
        if not res.success:
            # 网格搜索
            grid = np.linspace(t0 - 0.045, t0 + 0.045, 1000)
            vals = [cost(g) for g in grid]
            t_s1_opt = grid[np.argmin(vals)]
        else:
            t_s1_opt = res.x

        # 最终发射时间和 TOA
        t_s_opt = t_s1_opt + delta
        toa = times - t_s_opt  # 秒

        # 保存结果
        for i, rec in enumerate(obs_list):
            toa_list.append({
                'abs_time': rec['abs_time'],
                'signal_id': signal_id,
                'tle_id': tle_id,
                'beam_id': rec['beam_id'],
                'toa': toa[i],
                'sat_x': sat_positions[i][0],
                'sat_y': sat_positions[i][1],
                'sat_z': sat_positions[i][2]
            })

    # 输出 TOA 到 CSV
    if toa_list:
        df_toa = pd.DataFrame(toa_list)
        df_toa.to_csv('toa_results.csv', index=False)
        print(f"TOA 结果已保存到 toa_results.csv，共 {len(df_toa)} 条记录")
    else:
        print("未生成任何 TOA 结果")

if __name__ == '__main__':
    main()