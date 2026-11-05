"""Master runner cho toàn bộ Data-Cutting Pipeline (133k -> 35k cặp câu).

Quy trình chuẩn 7 bước:
  1. Step 0+1: Baseline stats + Exact deduplication
  2. Step 2: Near-duplicate removal (MinHash + LSH, Jaccard >= 0.93)
  3. Step 4+5: Length-ratio [0.5, 2.5] và length outlier [4, 100] tokens
  4. Step 3 (encode): LaBSE cross-lingual embedding & alignment score
  5. Step 3 (apply): Lọc theo ngưỡng alignment score (mặc định >= 0.5)
  6. Step 6+7: Stratified sampling theo bucket độ dài & kiểm tra vocab coverage (>= 85%)

Usage:
  python data_cut/pipeline.py [--target 35000] [--threshold 0.5] [--mode align]
"""
import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import time
from pathlib import Path

# Thêm thư mục chứa script vào sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_parser, resolve_paths, positive_int
from step0_1 import run_step0_1
from step2 import run_step2
from step4_5 import run_step4_5
from step3_encode import run_step3_encode
from step3_apply import run_step3_apply
from step6_7 import run_step6_7


def run_full_pipeline(
    src_dir: Path,
    out_dir: Path,
    target: int = 35000,
    threshold: float = 0.5,
    mode: str = "align",
    skip_encode_if_exists: bool = False,
    batch_size: int = 64,
    device: str = None
):
    start_time = time.time()
    print("=" * 70)
    print(" BẮT ĐẦU CHẠY DATA-CUTTING PIPELINE (133K -> 35K CẶP CÂU)")
    print(f" - Thư mục nguồn (SRC) : {src_dir}")
    print(f" - Thư mục đích  (OUT) : {out_dir}")
    print(f" - Mục tiêu (Target)   : {target} cặp câu")
    print(f" - Ngưỡng align score  : {threshold}")
    print(f" - Chế độ lấy mẫu      : {mode}")
    print("=" * 70)

    # 1. Step 0 + 1
    t0 = time.time()
    print("\n>>> [1/5] Chạy Step 0+1: Baseline stats & Exact Deduplication...")
    n1 = run_step0_1(src_dir, out_dir)
    print(f"--> Hoàn thành Step 0+1 trong {time.time() - t0:.2f}s | Còn lại: {n1} cặp")

    # 2. Step 2
    t0 = time.time()
    print("\n>>> [2/5] Chạy Step 2: Near-duplicate removal (MinHash/LSH)...")
    n2 = run_step2(out_dir, threshold=0.93)
    print(f"--> Hoàn thành Step 2 trong {time.time() - t0:.2f}s | Còn lại: {n2} cặp")

    # 3. Step 4 + 5
    t0 = time.time()
    print("\n>>> [3/5] Chạy Step 4+5: Lọc length-ratio & length-outlier...")
    n45 = run_step4_5(out_dir, ratio_lo=0.5, ratio_hi=2.5, len_lo=4, len_hi=100)
    print(f"--> Hoàn thành Step 4+5 trong {time.time() - t0:.2f}s | Còn lại: {n45} cặp")

    # 4. Step 3: Encode
    t0 = time.time()
    score_file = out_dir / "step3_scores.npy"
    if skip_encode_if_exists and score_file.is_file():
        print(f"\n>>> [4/5] Bỏ qua Step 3 Encode (đã tìm thấy {score_file})...")
    else:
        print("\n>>> [4/5] Chạy Step 3 Encode: Tính LaBSE alignment score...")
        run_step3_encode(out_dir, batch_size=batch_size, device=device)
        print(f"--> Hoàn thành Step 3 Encode trong {time.time() - t0:.2f}s")

    # 5. Step 3: Apply threshold
    t0 = time.time()
    print(f"\n>>> [4.5/5] Áp ngưỡng alignment score >= {threshold}...")
    n3 = run_step3_apply(out_dir, threshold=threshold)
    print(f"--> Hoàn thành Apply Threshold trong {time.time() - t0:.2f}s | Còn lại: {n3} cặp")

    # 6. Step 6 + 7: Stratified sampling & final export
    t0 = time.time()
    print(f"\n>>> [5/5] Chạy Step 6+7: Stratified Sampling ({target} mẫu) & Xuất dữ liệu cuối...")
    n_final = run_step6_7(src_dir, out_dir, target=target, mode=mode)
    print(f"--> Hoàn thành Step 6+7 trong {time.time() - t0:.2f}s | Tập cuối: {n_final} cặp")

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print(f" PIPELINE HOÀN TẤT THÀNH CÔNG TRONG {total_time:.2f} GIÂY ({total_time/60:.2f} PHÚT)!")
    print(f" Tập dữ liệu rút gọn chuẩn đã được lưu tại: {out_dir / 'final'}")
    print(f" Gồm các file: train.en, train.vi, tst2012.en, tst2012.vi, tst2013.en, tst2013.vi")
    print("=" * 70)
    return n_final


def main(argv=None):
    parser = build_parser("Data-Cutting Pipeline Runner (133k -> 35k)")
    parser.add_argument("--target", type=positive_int, default=35000, help="Số cặp câu mục tiêu cuối cùng (mặc định 35000)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Ngưỡng LaBSE alignment score (mặc định 0.5)")
    parser.add_argument("--mode", choices=["align", "rare"], default="align", help="Chế độ ưu tiên khi lấy mẫu ('align' hoặc 'rare')")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size khi encode LaBSE")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda hoặc cpu)")
    parser.add_argument("--skip-encode", action="store_true", help="Bỏ qua bước encode nếu đã có file step3_scores.npy")
    args = parser.parse_args(argv)

    src_dir, out_dir = resolve_paths(args)
    run_full_pipeline(
        src_dir=src_dir,
        out_dir=out_dir,
        target=args.target,
        threshold=args.threshold,
        mode=args.mode,
        skip_encode_if_exists=args.skip_encode,
        batch_size=args.batch_size,
        device=args.device
    )


if __name__ == "__main__":
    main()
