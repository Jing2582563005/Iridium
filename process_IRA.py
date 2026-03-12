import os
import re
import glob
from pathlib import Path


# IRA 行示例：
# IRA: p-1768899774 000000609.3153 1626266856  93% -72.40|-129.67|25.95 432 DL sat:104 beam:03 xyz=(-0509,+1154,+0972) pos=(+37.62/+113.80) alt=014 ...

IRA_RE = re.compile(
    r"""^IRA:\s+
        (?P<rec_ts>p-[-]?\d+)\s+                      # 录制时间戳 p-...
        (?P<int_time>\d+\.\d+)\s+                     # 内部时间 000000609.3153
        .*?                                           # 中间字段全部跳过（频率/置信度/信号电平/符号长度等）
        \bsat:(?P<sat>\d+)\b\s+                       # sat:104
        .*?
        \bxyz=\((?P<xyz>[^)]+)\)\s+                   # xyz=(...)
        \bpos=\((?P<pos>[^)]+)\)\s+                   # pos=(lat/lon)
        \balt=(?P<alt>[-+]?\d+)\b                     # alt=014
    """,
    re.VERBOSE
)


def process_one_file(in_path: Path, out_path: Path) -> tuple[int, int]:
    """
    读取一个 .parsed 文件，提取 IRA 指定字段，输出为 TSV（制表符分隔）文本。
    返回：(总行数, 命中的IRA行数)
    """
    total_lines = 0
    kept = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with in_path.open("r", encoding="utf-8", errors="ignore") as fin, \
            out_path.open("w", encoding="utf-8", newline="\n") as fout:

        # 写表头（你如果不想要表头，删掉这一行即可）
        fout.write("rec_ts\tint_time\tsat\txyz\tpos\talt\n")

        for line in fin:
            total_lines += 1
            line = line.strip()
            if not line.startswith("IRA:"):
                continue

            m = IRA_RE.match(line)
            if not m:
                # 有些 IRA 行字段顺序/空格可能略有差异，没匹配到就跳过
                continue

            kept += 1
            rec_ts = m.group("rec_ts")
            int_time = m.group("int_time")
            sat = m.group("sat")
            xyz = m.group("xyz")
            pos = m.group("pos")
            alt = m.group("alt")

            fout.write(f"{rec_ts}\t{int_time}\t{sat}\t{xyz}\t{pos}\t{alt}\n")

    return total_lines, kept


def main():
    # 目录结构（按你给的固定）
    base = Path("D:\Code\Iridium\Iridium TDOA")
    in_dir = base / "IRA_parsed" 
    out_dir = base / "IRA_processed"

    if not in_dir.exists():
        raise FileNotFoundError(f"输入目录不存在：{in_dir.resolve()}")

    files = sorted(in_dir.glob("*.parsed"))
    if not files:
        print(f"在 {in_dir.resolve()} 下没有找到 *.parsed 文件。")
        return

    print(f"输入目录: {in_dir.resolve()}")
    print(f"输出目录: {out_dir.resolve()}")
    print(f"发现 {len(files)} 个 parsed 文件，开始处理...\n")

    total_kept = 0
    for fp in files:
        out_fp = out_dir / fp.name  # 文件名保持完全一致
        total_lines, kept = process_one_file(fp, out_fp)
        total_kept += kept
        print(f"[OK] {fp.name}  总行数={total_lines}  IRA提取={kept}  ->  {out_fp.name}")

    print(f"\n完成。总共提取 IRA 记录 {total_kept} 条。")


if __name__ == "__main__":
    main()