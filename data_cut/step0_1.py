"""Bước 0 + Bước 1 của plan-cat-data-ielts: baseline stats + exact dedup.

In số lượng còn lại sau mỗi bước. Lưu intermediate dạng TSV (en\tvi) để chain bước sau.
"""
import re
import unicodedata
from pathlib import Path

SRC = Path("S:/BTL_261/DATH/iwslt15_en_vi")
OUT = Path("S:/BTL_261/DATH/data_cut")
OUT.mkdir(parents=True, exist_ok=True)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)  # bỏ space thừa trước dấu câu
    return s


def tokens(s: str):
    return s.split()


def pct(vals, p):
    if not vals:
        return 0
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def main():
    en_lines = [l.strip() for l in (SRC / "train.en").open(encoding="utf-8")]
    vi_lines = [l.strip() for l in (SRC / "train.vi").open(encoding="utf-8")]
    assert len(en_lines) == len(vi_lines)
    n0 = len(en_lines)

    # ---- Bước 0: baseline ----
    en_lens = [len(tokens(x)) for x in en_lines]
    vi_lens = [len(tokens(x)) for x in vi_lines]
    en_vocab = set()
    vi_vocab = set()
    for x in en_lines:
        en_vocab.update(tokens(x))
    for x in vi_lines:
        vi_vocab.update(tokens(x))
    print("=== BƯỚC 0: BASELINE ===")
    print(f"số cặp ban đầu            : {n0}")
    print(f"EN len  p50/p95/p99/max   : {pct(en_lens,50):.0f}/{pct(en_lens,95):.0f}/{pct(en_lens,99):.0f}/{max(en_lens)}")
    print(f"VI len  p50/p95/p99/max   : {pct(vi_lens,50):.0f}/{pct(vi_lens,95):.0f}/{pct(vi_lens,99):.0f}/{max(vi_lens)}")
    print(f"vocab độc nhất EN / VI    : {len(en_vocab)} / {len(vi_vocab)}")

    # ---- Bước 1: exact duplicate ----
    seen_pair = set()
    en_count = {}
    vi_count = {}
    kept = []
    dup_pair = 0
    for en, vi in zip(en_lines, vi_lines):
        ne, nv = norm(en), norm(vi)
        if not ne or not nv:
            dup_pair += 1  # coi cặp rỗng là loại
            continue
        key = (ne, nv)
        if key in seen_pair:
            dup_pair += 1
            continue
        seen_pair.add(key)
        en_count[ne] = en_count.get(ne, 0) + 1
        vi_count[nv] = vi_count.get(nv, 0) + 1
        kept.append((en, vi))
    n1 = len(kept)

    # one-sided conflict: cùng EN nhiều VI (hoặc ngược lại)
    en_conflict = {k for k, c in en_count.items() if c > 1}
    vi_conflict = {k for k, c in vi_count.items() if c > 1}
    one_sided = sum(
        1 for en, vi in kept if norm(en) in en_conflict or norm(vi) in vi_conflict
    )

    print("=== BƯỚC 1: EXACT DEDUP ===")
    print(f"loại exact-dup (+rỗng)    : {dup_pair}")
    print(f"còn lại sau bước 1        : {n1}")
    print(f"[info] cặp one-sided conflict (cùng EN nhiều VI hoặc ngược lại): {one_sided}  (chưa loại, chờ quyết định)")

    # lưu intermediate
    with (OUT / "step1.tsv").open("w", encoding="utf-8") as f:
        for en, vi in kept:
            f.write(en.replace("\t", " ") + "\t" + vi.replace("\t", " ") + "\n")
    print(f"đã lưu {OUT/'step1.tsv'}")


if __name__ == "__main__":
    main()
