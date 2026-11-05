"""Bước 3 (phần NẶNG): encode LaBSE + tính alignment score EN-VI cho từng cặp.

Lưu score ra step3_scores.npy (cùng thứ tự dòng với step45.tsv) để bước apply
ngưỡng chạy lại nhanh không cần encode lại.
"""
import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
import numpy as np
import torch

# Thêm thư mục chứa script vào sys.path để import common dù chạy ở đâu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_parser, resolve_paths, record_score_provenance

from sentence_transformers import SentenceTransformer


def run_step3_encode(out_dir: Path, batch_size: int = 64, device: str = None, model_name: str = "sentence-transformers/LaBSE"):
    out_dir = Path(out_dir)
    in_file = out_dir / "step45.tsv"
    if not in_file.is_file():
        raise FileNotFoundError(f"Missing input file: {in_file}. Run step4_5 first.")

    pairs = []
    with in_file.open(encoding="utf-8") as f:
        for line in f:
            en, vi = line.rstrip("\n").split("\t")
            pairs.append((en, vi))
    en_list = [p[0] for p in pairs]
    vi_list = [p[1] for p in pairs]
    n_pairs = len(pairs)
    print(f"Số cặp cần encode: {n_pairs}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Sử dụng thiết bị: {device}")
    print(f"Đang tải và khởi tạo mô hình: {model_name}...")
    model = SentenceTransformer(model_name, device=device)

    print("Đang encode tập tiếng Anh (EN)...")
    en_emb = model.encode(en_list, batch_size=batch_size, normalize_embeddings=True,
                          show_progress_bar=True, convert_to_numpy=True)
    print("Đang encode tập tiếng Việt (VI)...")
    vi_emb = model.encode(vi_list, batch_size=batch_size, normalize_embeddings=True,
                          show_progress_bar=True, convert_to_numpy=True)

    scores = (en_emb * vi_emb).sum(axis=1)
    score_file = out_dir / "step3_scores.npy"
    np.save(score_file, scores.astype(np.float32))

    # Ghi nhận provenance
    try:
        record_score_provenance(out_dir, n_pairs)
    except Exception as e:
        print(f"[Warning] Không thể ghi metadata provenance: {e}")

    print("=== HISTOGRAM ALIGNMENT SCORE (bucket 0.1) ===")
    hist, edges = np.histogram(scores, bins=np.arange(0, 1.01, 0.1))
    for h, e in zip(hist, edges):
        print(f"  score~{e:.1f}: {h:7d}")
    print(f"mean={scores.mean():.3f} p5={np.percentile(scores,5):.3f} p1={np.percentile(scores,1):.3f}")
    print(f"đã lưu {score_file}")
    return scores


def main(argv=None):
    parser = build_parser("Bước 3 (encode): Encode LaBSE và tính alignment score EN-VI.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size khi encode (mặc định 64)")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda hoặc cpu, mặc định tự phát hiện)")
    parser.add_argument("--model-name", type=str, default="sentence-transformers/LaBSE", help="Tên mô hình SentenceTransformer")
    args = parser.parse_args(argv)
    _, out_dir = resolve_paths(args)
    run_step3_encode(out_dir, batch_size=args.batch_size, device=args.device, model_name=args.model_name)


if __name__ == "__main__":
    main()
