"""Đường cong vocab coverage theo target sampling (nhẹ, không model).

Cho thấy coverage tăng thế nào khi tăng target, để nhóm chọn đánh đổi tốc độ/chất lượng.
"""
import sys
from pathlib import Path
from collections import defaultdict

OUT = Path("S:/BTL_261/DATH/data_cut")
SRC = Path("S:/BTL_261/DATH/iwslt15_en_vi")


def bucket_of(en, vi):
    m = max(len(en.split()), len(vi.split()))
    return min(m // 10 * 10, 100)


def main():
    rows = []
    with (OUT / "step3.tsv").open(encoding="utf-8") as f:
        for line in f:
            en, vi, sc = line.rstrip("\n").split("\t")
            rows.append((en, vi, float(sc)))
    n = len(rows)
    base_en, base_vi = set(), set()
    for l in (SRC / "train.en").open(encoding="utf-8"):
        base_en.update(l.split())
    for l in (SRC / "train.vi").open(encoding="utf-8"):
        base_vi.update(l.split())

    buckets = defaultdict(list)
    for r in rows:
        buckets[bucket_of(r[0], r[1])].append(r)
    for b in buckets:
        buckets[b].sort(key=lambda r: -r[2])

    print(f"{'target':>8} {'%data':>7} {'covEN':>7} {'covVI':>7}")
    for target in [35000, 50000, 70000, 90000, 110000, n]:
        target = min(target, n)
        quotas = {b: round(target * len(v) / n) for b, v in buckets.items()}
        picked, leftover = [], []
        for b, v in buckets.items():
            q = min(quotas[b], len(v))
            picked.extend(v[:q])
            leftover.extend(v[q:])
        if len(picked) < target:
            leftover.sort(key=lambda r: -r[2])
            picked.extend(leftover[: target - len(picked)])
        picked = picked[:target]
        fe = set()
        fv = set()
        for e, v, _ in picked:
            fe.update(e.split())
            fv.update(v.split())
        print(f"{target:>8} {100*target/n:>6.1f}% {len(fe & base_en)/len(base_en):>6.1%} {len(fv & base_vi)/len(base_vi):>6.1%}")


if __name__ == "__main__":
    main()
