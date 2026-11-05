"""Bước 6 + Bước 7: stratified sampling đạt target 30-40k + báo cáo + xuất data cuối.

Bucket theo trục độ dài (max(en,vi) token, bucket 10). Không có category nên 1 trục.
Trong mỗi bucket ưu tiên giữ align_score cao (cột 3 của step3.tsv) hoặc kết hợp độ phủ từ hiếm.
Usage: python step6_7.py [--target 35000] [--mode align]
"""
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Thêm thư mục chứa script vào sys.path để import common dù chạy ở đâu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_parser, resolve_paths, positive_int


def bucket_of(en, vi):
    m = max(len(en.split()), len(vi.split()))
    return min(m // 10 * 10, 100)


def run_step6_7(src_dir: Path, out_dir: Path, target: int = 35000, mode: str = "align"):
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)

    in_file = out_dir / "step3.tsv"
    if not in_file.is_file():
        raise FileNotFoundError(f"Missing input file: {in_file}. Run step3_apply first.")

    rows = []
    with in_file.open(encoding="utf-8") as f:
        for line in f:
            en, vi, sc = line.rstrip("\n").split("\t")
            rows.append((en, vi, float(sc)))
    n_clean = len(rows)

    # điểm "phủ từ hiếm": trọng số 1/freq cho mỗi từ độc nhất trong câu
    if mode == "rare":
        freq_en = Counter()
        freq_vi = Counter()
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
    base_en_path = src_dir / "train.en"
    base_vi_path = src_dir / "train.vi"
    base_vocab_en = set()
    base_vocab_vi = set()
    if base_en_path.is_file() and base_vi_path.is_file():
        with base_en_path.open(encoding="utf-8") as f:
            for l in f:
                base_vocab_en.update(l.strip().split())
        with base_vi_path.open(encoding="utf-8") as f:
            for l in f:
                base_vocab_vi.update(l.strip().split())

    fin_vocab_en = set()
    fin_vocab_vi = set()
    for e, v, _ in picked:
        fin_vocab_en.update(e.split())
        fin_vocab_vi.update(v.split())

    print("=== BƯỚC 7: KIỂM TRA SAU CẮT ===")
    if base_vocab_en and base_vocab_vi:
        cov_en = len(fin_vocab_en & base_vocab_en) / len(base_vocab_en)
        cov_vi = len(fin_vocab_vi & base_vocab_vi) / len(base_vocab_vi)
        print(f"vocab coverage EN : {cov_en:.1%}  (mục tiêu >=85%)")
        print(f"vocab coverage VI : {cov_vi:.1%}  (mục tiêu >=85%)")

    # xuất final
    final = out_dir / "final"
    final.mkdir(parents=True, exist_ok=True)
    with (final / "train.en").open("w", encoding="utf-8") as fe, \
         (final / "train.vi").open("w", encoding="utf-8") as fv:
        for e, v, _ in picked:
            fe.write(e + "\n")
            fv.write(v + "\n")
    with (final / "align_score.txt").open("w", encoding="utf-8") as fs:
        for _, _, s in picked:
            fs.write(f"{s:.4f}\n")
    print(f"đã xuất {final}/train.en, train.vi, align_score.txt ({n_final} cặp)")

    # Đồng bộ các tập validation (tst2012) và test (tst2013) sang thư mục final để tạo dataset hoàn chỉnh
    eval_files = ["tst2012.en", "tst2012.vi", "tst2013.en", "tst2013.vi"]
    for ef in eval_files:
        src_file = src_dir / ef
        dst_file = final / ef
        if src_file.is_file():
            shutil.copy2(src_file, dst_file)
            print(f"  [Đồng bộ] Đã copy {ef} -> {final}")

    return n_final


def main(argv=None):
    parser = build_parser("Bước 6 + Bước 7: Stratified sampling và xuất dataset cuối.")
    parser.add_argument("--target", type=positive_int, default=35000, help="Số cặp câu mục tiêu (mặc định 35000)")
    parser.add_argument("--mode", choices=["align", "rare"], default="align", help="Chế độ ưu tiên ('align' hoặc 'rare')")
    args = parser.parse_args(argv)
    src_dir, out_dir = resolve_paths(args)
    run_step6_7(src_dir, out_dir, target=args.target, mode=args.mode)


if __name__ == "__main__":
    main()
