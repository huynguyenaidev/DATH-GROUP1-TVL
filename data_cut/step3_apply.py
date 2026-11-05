"""Bước 3 (phần NHẸ): áp ngưỡng alignment score lên step45.tsv + step3_scores.npy.

Chạy lại nhanh mỗi khi muốn đổi ngưỡng mà không encode lại.
Usage: python step3_apply.py [--threshold 0.5]
"""
import sys
from pathlib import Path
import numpy as np

# Thêm thư mục chứa script vào sys.path để import common dù chạy ở đâu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_parser, resolve_paths, verify_score_provenance


def run_step3_apply(out_dir: Path, threshold: float = 0.5):
    out_dir = Path(out_dir)
    tsv_file = out_dir / "step45.tsv"
    score_file = out_dir / "step3_scores.npy"

    if not tsv_file.is_file():
        raise FileNotFoundError(f"Missing {tsv_file}. Run step4_5 first.")
    if not score_file.is_file():
        raise FileNotFoundError(f"Missing {score_file}. Run step3_encode first.")

    # Kiểm tra tính toàn vẹn (provenance) nếu có file metadata
    try:
        verify_score_provenance(out_dir)
    except Exception as e:
        print(f"[Info] Provenance check: {e}")

    scores = np.load(score_file)
    pairs = []
    with tsv_file.open(encoding="utf-8") as f:
        for line in f:
            en, vi = line.rstrip("\n").split("\t")
            pairs.append((en, vi))
    assert len(pairs) == len(scores), f"Mismatched counts: {len(pairs)} pairs vs {len(scores)} scores"

    keep_mask = scores >= threshold
    kept = [(p, s) for p, s, k in zip(pairs, scores, keep_mask) if k]
    removed = int((~keep_mask).sum())

    print(f"=== BƯỚC 3: ALIGNMENT (LaBSE), ngưỡng={threshold} ===")
    print(f"đầu vào                   : {len(pairs)}")
    print(f"loại misaligned (score<{threshold}) : {removed}")
    print(f"còn lại sau bước 3        : {len(kept)}")

    out_file = out_dir / "step3.tsv"
    with out_file.open("w", encoding="utf-8") as f:
        for (en, vi), s in kept:
            f.write(f"{en}\t{vi}\t{s:.4f}\n")
    print(f"đã lưu {out_file} (kèm cột align_score)")
    return len(kept)


def main(argv=None):
    parser = build_parser("Bước 3 (apply): Áp ngưỡng alignment score.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Ngưỡng alignment score (mặc định 0.5)")
    args = parser.parse_args(argv)
    _, out_dir = resolve_paths(args)
    run_step3_apply(out_dir, threshold=args.threshold)


if __name__ == "__main__":
    main()
