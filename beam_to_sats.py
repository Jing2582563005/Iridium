import csv
import math
from pathlib import Path
from datetime import datetime, timezone

from sgp4.api import Satrec, jday

# ========= 你这套数据的时间定义 =========
# 绝对时间 = startts(秒) + 内部时间(毫秒)/1000
# bitsparser 里是：startts*1e9 + int(float(timestamp)*1e6)


# ========= WGS84 常量 =========
WGS84_A = 6378.137  # km
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def parse_signal_to_tle(csv_path: Path) -> dict[int, int]:
    """读 Signal ID -> TLE ID 映射"""
    mapping = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            s = int(row["Signal ID"])
            t = int(row["TLE ID"])
            mapping[s] = t
    return mapping


def load_tle_dict(tle_path: Path) -> dict[int, Satrec]:
    """
    读取 3 行一组的 TLE：
      IRIDIUM 146
      1 xxxxx
      2 xxxxx
    用名字行末尾数字作为 key（TLE ID）。
    """
    lines = [ln.strip() for ln in tle_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    sats = {}
    i = 0
    while i + 2 < len(lines):
        name = lines[i]
        l1 = lines[i + 1]
        l2 = lines[i + 2]
        # 粗略判断是不是 TLE 三行
        if not (l1.startswith("1 ") and l2.startswith("2 ")):
            i += 1
            continue
        # 从名字行里抓最后一个整数当 TLE ID（比如 "IRIDIUM 146" -> 146）
        parts = name.split()
        tle_id = None
        for p in reversed(parts):
            if p.isdigit():
                tle_id = int(p)
                break
        if tle_id is not None:
            sats[tle_id] = Satrec.twoline2rv(l1, l2)
        i += 3
    return sats


def unix_to_jd(unix_seconds: float):
    """unix 秒 -> (jd, fr)"""
    dt = datetime.fromtimestamp(unix_seconds, tz=timezone.utc)
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6)
    return jd, fr


def gmst_from_jd(jd: float) -> float:
    """
    近似 GMST（弧度），足够把 TEME 旋到 ECEF 做定位用。
    Vallado 常用近似式。
    """
    T = (jd - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600 + 8640184.812866) * T
        + 0.093104 * T * T
        - 6.2e-6 * T * T * T
    )
    gmst_sec = gmst_sec % 86400.0
    if gmst_sec < 0:
        gmst_sec += 86400.0
    return 2.0 * math.pi * (gmst_sec / 86400.0)


def teme_to_ecef_km(r_teme_km, jd: float):
    """TEME -> ECEF（仅用 GMST 绕 z 轴旋转的近似）"""
    gmst = gmst_from_jd(jd)
    c = math.cos(gmst)
    s = math.sin(gmst)
    x, y, z = r_teme_km
    # 旋转到地固
    x_e = c * x + s * y
    y_e = -s * x + c * y
    z_e = z
    return (x_e, y_e, z_e)


def ecef_to_lla_km(x: float, y: float, z: float):
    """
    ECEF(km) -> (lat_deg, lon_deg, alt_km)  WGS84
    """
    lon = math.atan2(y, x)
    p = math.hypot(x, y)

    # 初值
    lat = math.atan2(z, p * (1 - WGS84_E2))
    for _ in range(8):
        sin_lat = math.sin(lat)
        N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat * sin_lat)
        alt = p / math.cos(lat) - N
        lat_new = math.atan2(z, p * (1 - WGS84_E2 * (N / (N + alt))))
        if abs(lat_new - lat) < 1e-12:
            lat = lat_new
            break
        lat = lat_new

    sin_lat = math.sin(lat)
    N = WGS84_A / math.sqrt(1 - WGS84_E2 * sin_lat * sin_lat)
    alt = p / math.cos(lat) - N

    lat_deg = math.degrees(lat)
    lon_deg = math.degrees(lon)
    # 把经度归一到 [-180, 180]
    if lon_deg > 180:
        lon_deg -= 360
    if lon_deg < -180:
        lon_deg += 360
    return lat_deg, lon_deg, alt


def parse_rec_ts(rec_ts: str) -> int:
    """'p-1768899774' -> 1768899774"""
    # 你这儿一般是 p-<unixsec>
    return int(rec_ts.split("p-")[-1])


def process_file(in_fp: Path, out_fp: Path, sig2tle: dict[int, int], tle_sats: dict[int, Satrec]):
    out_fp.parent.mkdir(parents=True, exist_ok=True)

    with in_fp.open("r", encoding="utf-8", errors="ignore") as fin, \
         out_fp.open("w", encoding="utf-8", newline="\n") as fout:

        header = fin.readline().strip()
        # 兼容你之前输出：rec_ts\tint_time\tsat\txyz\tpos\talt
        fout.write(header + "\n")

        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 6:
                # 格式不对就原样写（别让脚本崩了）
                fout.write(line + "\n")
                continue

            rec_ts, int_time, sat_str, xyz_str, pos_str, alt_str = parts[:6]

            try:
                alt_km = float(alt_str)
            except ValueError:
                fout.write(line + "\n")
                continue

            # 只处理 alt < 100（波束投影）
            if alt_km >= 100:
                fout.write(line + "\n")
                continue

            try:
                signal_id = int(sat_str)
            except ValueError:
                fout.write(line + "\n")
                continue

            if signal_id not in sig2tle:
                # 没映射：只能保留原值
                fout.write(line + "\n")
                continue

            tle_id = sig2tle[signal_id]
            satrec = tle_sats.get(tle_id)
            if satrec is None:
                fout.write(line + "\n")
                continue

            # 计算绝对 unix 时间
            try:
                startts = parse_rec_ts(rec_ts)  # 秒
                ms_offset = float(int_time)     # 毫秒（允许小数）
                unix_time = startts + ms_offset / 1000.0
            except Exception:
                fout.write(line + "\n")
                continue

            # SGP4 传播：得到 TEME (km)
            jd, fr = unix_to_jd(unix_time)
            e, r_teme, v_teme = satrec.sgp4(jd, fr)
            if e != 0:
                # 传播失败就不替换
                fout.write(line + "\n")
                continue

            # TEME -> ECEF
            r_ecef = teme_to_ecef_km(r_teme, jd + fr)
            lat, lon, alt_sat = ecef_to_lla_km(*r_ecef)

            # 按你之前 xyz 的风格输出：-0555,+1019,+1090（单位 km，取整）
            xk, yk, zk = r_ecef
            xyz_out = f"{int(round(xk)):+05d},{int(round(yk)):+05d},{int(round(zk)):+05d}"
            pos_out = f"{lat:+.2f}/{lon:+.2f}"
            alt_out = f"{alt_sat:.3f}"  # km，保留 3 位小数（你也可以改成取整）

            new_line = "\t".join([rec_ts, int_time, sat_str, xyz_out, pos_out, alt_out])
            fout.write(new_line + "\n")


def main():
    base = Path(r"D:\Code\Iridium\Iridium TDOA")  # 你给的根目录
    in_dir = base / "IRA_processed"
    out_dir = base / "beam_to_sats"
    tle_path = base / "iridium-NEXT.txt"
    map_path = base / "signal_to_TLE.csv"

    if not in_dir.exists():
        raise FileNotFoundError(f"找不到输入目录：{in_dir}")
    if not tle_path.exists():
        raise FileNotFoundError(f"找不到 TLE 文件：{tle_path}")
    if not map_path.exists():
        raise FileNotFoundError(f"找不到映射 CSV：{map_path}")

    sig2tle = parse_signal_to_tle(map_path)
    tle_sats = load_tle_dict(tle_path)

    files = sorted(in_dir.glob("*.parsed"))
    if not files:
        print(f"在 {in_dir} 没找到 *.parsed")
        return

    print(f"输入：{in_dir}")
    print(f"输出：{out_dir}")
    print(f"TLE：{tle_path}")
    print(f"映射：{map_path}")
    print(f"共 {len(files)} 个文件，开始处理...\n")

    for fp in files:
        out_fp = out_dir / fp.name
        process_file(fp, out_fp, sig2tle, tle_sats)
        print(f"[OK] {fp.name} -> {out_fp.name}")

    print("\n完成。")


if __name__ == "__main__":
    main()