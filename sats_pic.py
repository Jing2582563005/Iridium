import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# =========================
# 接收机位置
# =========================
RX_LAT = 39.981819
RX_LON = 116.347310
RX_ALT = 0


# =========================
# WGS84
# =========================
A = 6378.137
F = 1 / 298.257223563
E2 = F * (2 - F)


# =========================
# 坐标转换
# =========================
def lla_to_ecef(lat, lon, alt):

    lat = np.radians(lat)
    lon = np.radians(lon)

    N = A / np.sqrt(1 - E2 * np.sin(lat)**2)

    x = (N + alt) * np.cos(lat) * np.cos(lon)
    y = (N + alt) * np.cos(lat) * np.sin(lon)
    z = (N * (1 - E2) + alt) * np.sin(lat)

    return np.array([x, y, z])


def ecef_to_enu(sat_xyz, rx_xyz):

    lat = np.radians(RX_LAT)
    lon = np.radians(RX_LON)

    dx = sat_xyz - rx_xyz

    t = np.array([
        [-np.sin(lon), np.cos(lon), 0],
        [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)],
        [np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]
    ])

    return t @ dx


def enu_to_az_el(enu):

    e, n, u = enu

    horiz = np.sqrt(e**2 + n**2)

    az = np.degrees(np.arctan2(e, n))
    if az < 0:
        az += 360

    el = np.degrees(np.arctan2(u, horiz))

    return az, el


# =========================
# 读取数据
# =========================
def read_file(file):

    sats = {}

    with open(file, "r") as f:

        next(f)

        for line in f:

            parts = line.strip().split("\t")

            sat = int(parts[2])

            x, y, z = [float(v) for v in parts[3].split(",")]

            if sat not in sats:
                sats[sat] = []

            sats[sat].append(np.array([x, y, z]))

    return sats


# =========================
# 绘制 skyplot
# =========================
def draw_skyplot(file):

    sats = read_file(file)

    rx_xyz = lla_to_ecef(RX_LAT, RX_LON, RX_ALT)

    fig = plt.figure(figsize=(7,7))
    ax = fig.add_subplot(111, polar=True)

    # 极坐标设置
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    # skyplot r轴
    ax.set_rlim(0, 90)

    ax.set_rticks([0,10,20,30,40,50,60,70,80,90])

    ax.set_rlabel_position(180)

    for sat, xyz_list in sats.items():

        az_list = []
        r_list = []

        for xyz in xyz_list:

            enu = ecef_to_enu(xyz, rx_xyz)

            az, el = enu_to_az_el(enu)

            if el > 0:     # 只画地平线以上

                az_list.append(np.radians(az))

                r_list.append(90 - el)

        if len(az_list) > 1:

            ax.plot(az_list, r_list, label=str(sat))

            ax.scatter(az_list[-1], r_list[-1])

    ax.set_title(file.stem, fontsize=16)

    ax.legend(loc="center left", bbox_to_anchor=(1.15,0.5))

    plt.tight_layout()

    out_dir = Path("skyplots")
    out_dir.mkdir(exist_ok=True)

    plt.savefig(out_dir / (file.stem + ".png"), dpi=300)

    plt.close()


# =========================
# 主程序
# =========================
def main():

    folder = Path("beam_to_sats")

    files = sorted(folder.glob("*.parsed"))

    for f in files:

        print("Drawing:", f.name)

        draw_skyplot(f)


if __name__ == "__main__":
    main()