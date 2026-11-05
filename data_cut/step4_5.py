"""Bước 4 + Bước 5: lọc length-ratio bất thường + outlier độ dài tuyệt đối.

In phân phối (dạng text histogram) trước khi áp ngưỡng để nhóm kiểm tra.
Ngưỡng khởi điểm theo plan: ratio [0.5, 2.5]; độ dài token [4, 100] mỗi vế.
"""
import sys
from collections import Counter
from pathlib import Path

# Thêm thư mục chứa script vào sys.path để import common dù chạy ở đâu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_parser, resolve_paths


def run_step4_5(out_dir: Path, ratio_lo: float = 0.5, ratio_hi: float = 2.5, len_lo: int = 4, len_hi: int = 100):
    out_dir = Path(out_dir)
    in_file = out_dir / "step2.tsv"
    if not in_file.is_file():
        raise FileNotFoundError(f"Missing input file: {in_file}. Run step2 first.")

    pairs = []
    with in_file.open(encoding="utf-8") as f:
        for line in f:
            en, vi = line.rstrip("\n").split("\t")
            pairs.append((en, vi))
    n_in = len(pairs)

    # phân phối ratio (text histogram)
    ratio_buckets = Counter()
    for en, vi in pairs:
        le, lv = len(en.split()), len(vi.split())
        r = lv / le if le else 99
        ratio_buckets[min(int(r * 2) / 2, 4.0)] += 1
    print("=== phân phối ratio (vi/en), bucket 0.5 ===")
    for k in sorted(ratio_buckets):
        print(f"  ratio~{k:4.1f}: {ratio_buckets[k]:7d}")

    # phân phối độ dài (bucket 10)
    len_buckets = Counter()
    for en, vi in pairs:
        m = max(len(en.split()), len(vi.split()))
        len_buckets[min(m // 10 * 10, 100)] += 1
    print("=== phân phối max(en,vi) token, bucket 10 ===")
    for k in sorted(len_buckets):
        print(f"  len~{k:3d}: {len_buckets[k]:7d}")

    kept = []
    drop_ratio = 0
    drop_len = 0
    for en, vi in pairs:
        le, lv = len(en.split()), len(vi.split())
        r = lv / le if le else 99
        if r < ratio_lo or r > ratio_hi:
            drop_ratio += 1
            continue
        if le < len_lo or lv < len_lo or le > len_hi or lv > len_hi:
            drop_len += 1
            continue
        kept.append((en, vi))

    print("=== BƯỚC 4+5: RATIO + LENGTH OUTLIER ===")
    print(f"đầu vào                   : {n_in}")
    print(f"loại do ratio ngoài [{ratio_lo},{ratio_hi}] : {drop_ratio}")
    print(f"loại do độ dài ngoài [{len_lo},{len_hi}]  : {drop_len}")
    print(f"còn lại sau bước 4+5      : {len(kept)}")

    out_file = out_dir / "step45.tsv"
    with out_file.open("w", encoding="utf-8") as f:
        for en, vi in kept:
            f.write(en + "\t" + vi + "\n")
    print(f"đã lưu {out_file} ({len(kept)} cặp)")
    return len(kept)


def main(argv=None):
    parser = build_parser("Bước 4 + Bước 5: lọc length-ratio bất thường + outlier độ dài tuyệt đối.")
    parser.add_argument("--ratio-lo", type=float, default=0.5, help="Ngưỡng dưới length ratio (mặc định 0.5)")
    parser.add_argument("--ratio-hi", type=float, default=2.5, help="Ngưỡng trên length ratio (mặc định 2.5)")
    parser.add_argument("--len-lo", type=int, default=4, help="Độ dài tối thiểu (mặc định 4)")
    parser.add_argument("--len-hi", type=int, default=100, help="Độ dài tối đa (mặc định 100)")
    args = parser.parse_args(argv)
    _, out_dir = resolve_paths(args)
    run_step4_5(out_dir, ratio_lo=args.ratio_lo, ratio_hi=args.ratio_hi, len_lo=args.len_lo, len_hi=args.len_hi)


if __name__ == "__main__":
    main()
