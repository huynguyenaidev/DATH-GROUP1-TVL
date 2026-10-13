"""Bước 3 (phần NHẸ): áp ngưỡng alignment score lên step45.tsv + step3_scores.npy.

Chạy lại nhanh mỗi khi muốn đổi ngưỡng mà không encode lại.
Usage: python step3_apply.py [threshold]   (mặc định 0.5)
"""
import sys
import numpy as np
from pathlib import Path

OUT = Path("S:/BTL_261/DATH/data_cut")


def main():
    thr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    scores = np.load(OUT / "step3_scores.npy")
    pairs = []
    with (OUT / "step45.tsv").open(encoding="utf-8") as f:
        for line in f:
            en, vi = line.rstrip("\n").split("\t")
            pairs.append((en, vi))
    assert len(pairs) == len(scores)

    keep_mask = scores >= thr
    kept = [(p, s) for p, s, k in zip(pairs, scores, keep_mask) if k]
    removed = int((~keep_mask).sum())

    print(f"=== BƯỚC 3: ALIGNMENT (LaBSE), ngưỡng={thr} ===")
    print(f"đầu vào                   : {len(pairs)}")
    print(f"loại misaligned (score<{thr}) : {removed}")
    print(f"còn lại sau bước 3        : {len(kept)}")

    with (OUT / "step3.tsv").open("w", encoding="utf-8") as f:
        for (en, vi), s in kept:
            f.write(f"{en}\t{vi}\t{s:.4f}\n")
    print(f"đã lưu {OUT/'step3.tsv'} (kèm cột align_score)")


if __name__ == "__main__":
    main()
