"""Bước 6 + Bước 7: stratified sampling đạt target 30-40k + báo cáo + xuất data cuối.

Bucket theo trục độ dài (max(en,vi) token, bucket 10). Không có category nên 1 trục.
Trong mỗi bucket ưu tiên giữ align_score cao (cột 3 của step3.tsv).
Usage: python step6_7.py [target]   (mặc định 35000)
"""
import sys
from pathlib import Path
from collections import Counter, defaultdict

OUT = Path("S:/BTL_261/DATH/data_cut")
SRC = Path("S:/BTL_261/DATH/iwslt15_en_vi")


def bucket_of(en, vi):
    m = max(len(en.split()), len(vi.split()))
    return min(m // 10 * 10, 100)


def main():
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 35000
    mode = sys.argv[2] if len(sys.argv) > 2 else "align"  # 'align' | 'rare'
    rows = []
    with (OUT / "step3.tsv").open(encoding="utf-8") as f:
        for line in f:
            en, vi, sc = line.rstrip("\n").split("\t")
            rows.append((en, vi, float(sc)))
    n_clean = len(rows)

    # điểm "phủ từ hiếm": trọng số 1/freq cho mỗi từ độc nhất trong câu
    if mode == "rare":
        from collections import Counter as _C
        freq_en = _C()
        freq_vi = _C()
        for en, vi, _ in rows:
            freq_en.update(set(en.split()))
            freq_vi.update(set(vi.split()))
        rarity = []
        for en, vi, _ in rows:
            r = sum(1.0 / freq_en[w] for w in set(en.split()))
            r += sum(1.0 / freq_vi[w] for w in set(vi.split()))
            rarity.append(r)
        rmax = max(rarity) or 1.0
        prio = [0.6 * (r / rmax) + 0.4 * s for (_, _, s), r in zip(rows, rarity)]
    else:
        prio = [s for _, _, s in rows]

    # ---- Bước 6: stratified sampling ----
    buckets = defaultdict(list)
    for r, p in zip(rows, prio):
        buckets[bucket_of(r[0], r[1])].append((p, r))
    for b in buckets:
        buckets[b].sort(key=lambda t: -t[0])  # ưu tiên điểm priority (rare hoặc align)

    quotas = {b: round(target * len(v) / n_clean) for b, v in buckets.items()}
    picked = []
    leftover_pool = []
    for b, v in buckets.items():
        q = min(quotas[b], len(v))
        picked.extend(v[:q])
        leftover_pool.extend(v[q:])
    # top-up nếu thiếu (do bucket nhỏ không đủ quota)
    if len(picked) < target:
        leftover_pool.sort(key=lambda t: -t[0])
        picked.extend(leftover_pool[: target - len(picked)])
    picked = [r for _, r in picked[:target]]
    n_final = len(picked)

    print("=== BƯỚC 6: STRATIFIED SAMPLING ===")
    print(f"tập đã sạch (sau b3)      : {n_clean}")
    print(f"target                    : {target}")
    print(f"số cuối cùng              : {n_final}")
    print("tỷ lệ bucket trước/sau (%):")
    after_cnt = Counter(bucket_of(e, v) for e, v, _ in picked)
    for b in sorted(buckets):
        before = 100 * len(buckets[b]) / n_clean
        after = 100 * after_cnt.get(b, 0) / n_final
        print(f"  len~{b:3d}: trước {before:5.1f}%  sau {after:5.1f}%")

    # ---- Bước 7: báo cáo so sánh + vocab coverage ----
    base_en = [l.strip() for l in (SRC / "train.en").open(encoding="utf-8")]
    base_vi = [l.strip() for l in (SRC / "train.vi").open(encoding="utf-8")]
    base_vocab_en = set()
    base_vocab_vi = set()
    for x in base_en:
        base_vocab_en.update(x.split())
    for x in base_vi:
        base_vocab_vi.update(x.split())
    fin_vocab_en = set()
    fin_vocab_vi = set()
    for e, v, _ in picked:
        fin_vocab_en.update(e.split())
        fin_vocab_vi.update(v.split())
    cov_en = len(fin_vocab_en & base_vocab_en) / len(base_vocab_en)
    cov_vi = len(fin_vocab_vi & base_vocab_vi) / len(base_vocab_vi)

    print("=== BƯỚC 7: KIỂM TRA SAU CẮT ===")
    print(f"vocab coverage EN : {cov_en:.1%}  (mục tiêu >=85%)")
    print(f"vocab coverage VI : {cov_vi:.1%}  (mục tiêu >=85%)")

    # xuất final (không chia train/val/test)
    final = OUT / "final"
    final.mkdir(parents=True, exist_ok=True)
    with (final / "train.en").open("w", encoding="utf-8") as fe, \
         (final / "train.vi").open("w", encoding="utf-8") as fv:
        for e, v, _ in picked:
            fe.write(e + "\n")
            fv.write(v + "\n")
    with (final / "align_score.txt").open("w", encoding="utf-8") as fs:
        for _, _, s in picked:
            fs.write(f"{s:.4f}\n")
    print(f"đã xuất {final}/train.en, train.vi, align_score.txt  ({n_final} cặp)")


if __name__ == "__main__":
    main()
