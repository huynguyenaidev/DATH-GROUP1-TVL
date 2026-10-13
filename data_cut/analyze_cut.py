"""Phân tích bản data đã cắt (35k) + gộp thành 1 file duy nhất để gửi.

Chỉ số: độ dài, vocab, OOV trên test thật (tst2013), align score, dup, ước tính step train.
"""
import numpy as np
from pathlib import Path

OUT = Path("S:/BTL_261/DATH/data_cut")
SRC = Path("S:/BTL_261/DATH/iwslt15_en_vi")
FIN = OUT / "final"


def pct(vals, p):
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def main():
    en = [l.rstrip("\n") for l in (FIN / "train.en").open(encoding="utf-8")]
    vi = [l.rstrip("\n") for l in (FIN / "train.vi").open(encoding="utf-8")]
    sc = [float(x) for x in (FIN / "align_score.txt").open(encoding="utf-8")]
    n = len(en)
    en_lens = [len(x.split()) for x in en]
    vi_lens = [len(x.split()) for x in vi]
    cut_vocab_en = set()
    cut_vocab_vi = set()
    for x in en:
        cut_vocab_en.update(x.split())
    for x in vi:
        cut_vocab_vi.update(x.split())

    # vocab full (baseline) de so sanh OOV
    full_en = set()
    full_vi = set()
    for l in (SRC / "train.en").open(encoding="utf-8"):
        full_en.update(l.split())
    for l in (SRC / "train.vi").open(encoding="utf-8"):
        full_vi.update(l.split())

    # OOV tren test that (tst2013)
    def oov(path, vocab):
        tot = 0
        oo = 0
        for l in path.open(encoding="utf-8"):
            for w in l.split():
                tot += 1
                if w not in vocab:
                    oo += 1
        return oo / tot if tot else 0.0

    oov_en_cut = oov(SRC / "tst2013.en", cut_vocab_en)
    oov_en_full = oov(SRC / "tst2013.en", full_en)
    oov_vi_cut = oov(SRC / "tst2013.vi", cut_vocab_vi)
    oov_vi_full = oov(SRC / "tst2013.vi", full_vi)

    dup = n - len(set(zip(en, vi)))

    print("=== NHẬN XÉT BẢN ĐÃ CẮT (35k) ===")
    print(f"số cặp                    : {n}")
    print(f"EN len p50/p95/max        : {pct(en_lens,50):.0f}/{pct(en_lens,95):.0f}/{max(en_lens)}")
    print(f"VI len p50/p95/max        : {pct(vi_lens,50):.0f}/{pct(vi_lens,95):.0f}/{max(vi_lens)}")
    print(f"vocab cut  EN/VI          : {len(cut_vocab_en)}/{len(cut_vocab_vi)}")
    print(f"vocab full EN/VI          : {len(full_en)}/{len(full_vi)}")
    print(f"coverage   EN/VI          : {len(cut_vocab_en&full_en)/len(full_en):.1%}/{len(cut_vocab_vi&full_vi)/len(full_vi):.1%}")
    print(f"OOV tst2013 EN cut/full   : {oov_en_cut:.2%} / {oov_en_full:.2%}")
    print(f"OOV tst2013 VI cut/full   : {oov_vi_cut:.2%} / {oov_vi_full:.2%}")
    print(f"align score mean/min/p5   : {np.mean(sc):.3f}/{np.min(sc):.3f}/{np.percentile(sc,5):.3f}")
    print(f"exact dup trong bản cắt   : {dup}")
    print(f"step/epoch (bs=8) cut/full: {n//8} / {133317//8}  (~{133317/n:.1f}x ít hơn)")

    # gộp 1 file duy nhất
    single = OUT / "iwslt15_cut_35k.tsv"
    with single.open("w", encoding="utf-8") as f:
        for e, v, s in zip(en, vi, sc):
            f.write(f"{e}\t{v}\t{s:.4f}\n")
    print(f"\nĐÃ GỘP 1 FILE: {single}  ({n} dòng, cột: en\\tvi\\talign_score)")


if __name__ == "__main__":
    main()
