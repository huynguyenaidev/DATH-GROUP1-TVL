"""Bước 3 (phần NẶNG): encode LaBSE + tính alignment score EN-VI cho từng cặp.

Lưu score ra step3_scores.npy (cùng thứ tự dòng với step45.tsv) để bước apply
ngưỡng chạy lại nhanh không cần encode lại.
"""
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

OUT = Path("S:/BTL_261/DATH/data_cut")


def main():
    pairs = []
    with (OUT / "step45.tsv").open(encoding="utf-8") as f:
        for line in f:
            en, vi = line.rstrip("\n").split("\t")
            pairs.append((en, vi))
    en_list = [p[0] for p in pairs]
    vi_list = [p[1] for p in pairs]
    print(f"số cặp cần encode: {len(pairs)}")

    model = SentenceTransformer("sentence-transformers/LaBSE", device="cuda")
    en_emb = model.encode(en_list, batch_size=64, normalize_embeddings=True,
                          show_progress_bar=True, convert_to_numpy=True)
    vi_emb = model.encode(vi_list, batch_size=64, normalize_embeddings=True,
                          show_progress_bar=True, convert_to_numpy=True)
    scores = (en_emb * vi_emb).sum(axis=1)
    np.save(OUT / "step3_scores.npy", scores.astype(np.float32))

    print("=== histogram alignment score (bucket 0.1) ===")
    hist, edges = np.histogram(scores, bins=np.arange(0, 1.01, 0.1))
    for h, e in zip(hist, edges):
        print(f"  score~{e:.1f}: {h:7d}")
    print(f"mean={scores.mean():.3f} p5={np.percentile(scores,5):.3f} p1={np.percentile(scores,1):.3f}")
    print(f"đã lưu {OUT/'step3_scores.npy'}")


if __name__ == "__main__":
    main()
