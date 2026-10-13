"""Bước 4 + Bước 5: lọc length-ratio bất thường + outlier độ dài tuyệt đối.

In phân phối (dạng text histogram) trước khi áp ngưỡng để nhóm kiểm tra.
Ngưỡng khởi điểm theo plan: ratio [0.5, 2.5]; độ dài token [4, 100] mỗi vế.
"""
from pathlib import Path
from collections import Counter

OUT = Path("S:/BTL_261/DATH/data_cut")
RATIO_LO, RATIO_HI = 0.5, 2.5
LEN_LO, LEN_HI = 4, 100


def main():
    pairs = []
    with (OUT / "step2.tsv").open(encoding="utf-8") as f:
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
        if r < RATIO_LO or r > RATIO_HI:
            drop_ratio += 1
            continue
        if le < LEN_LO or lv < LEN_LO or le > LEN_HI or lv > LEN_HI:
            drop_len += 1
            continue
        kept.append((en, vi))

    print("=== BƯỚC 4+5: RATIO + LENGTH OUTLIER ===")
    print(f"đầu vào                   : {n_in}")
    print(f"loại do ratio ngoài [{RATIO_LO},{RATIO_HI}] : {drop_ratio}")
    print(f"loại do độ dài ngoài [{LEN_LO},{LEN_HI}]  : {drop_len}")
    print(f"còn lại sau bước 4+5      : {len(kept)}")

    with (OUT / "step45.tsv").open("w", encoding="utf-8") as f:
        for en, vi in kept:
            f.write(en + "\t" + vi + "\n")
    print(f"đã lưu {OUT/'step45.tsv'}")


if __name__ == "__main__":
    main()
