"""Bước 2: loại near-duplicate bằng MinHash + MinHashLSH (datasketch).

Shingle = 3-gram token của cả hai vế EN+VI (near-dup = cả cặp giống nhau).
Ngưỡng Jaccard 0.93; giữ 1 đại diện đầu tiên mỗi cụm (greedy theo thứ tự).
"""
from pathlib import Path
from datasketch import MinHash, MinHashLSH

OUT = Path("S:/BTL_261/DATH/data_cut")
THR = 0.93
NUM_PERM = 128


def norm(s):
    return s.strip()


def shingles(en, vi):
    sh = set()
    for side in (en, vi):
        toks = side.split()
        if len(toks) < 3:
            sh.add(" ".join(toks))
            continue
        for i in range(len(toks) - 2):
            sh.add(toks[i] + " " + toks[i + 1] + " " + toks[i + 2])
    return sh


def main():
    pairs = []
    with (OUT / "step1.tsv").open(encoding="utf-8") as f:
        for line in f:
            en, vi = line.rstrip("\n").split("\t")
            pairs.append((en, vi))
    n_in = len(pairs)

    lsh = MinHashLSH(threshold=THR, num_perm=NUM_PERM)
    kept = []
    kept_mh = {}
    removed = 0
    for idx, (en, vi) in enumerate(pairs):
        m = MinHash(num_perm=NUM_PERM)
        for sh in shingles(en, vi):
            m.update(sh.encode("utf-8"))
        dup = False
        for cand in lsh.query(m):
            if m.jaccard(kept_mh[cand]) >= THR:
                dup = True
                break
        if dup:
            removed += 1
        else:
            key = str(idx)
            lsh.insert(key, m)
            kept_mh[key] = m
            kept.append((en, vi))
        if (idx + 1) % 20000 == 0:
            print(f"  ...đã xử lý {idx+1}/{n_in}, loại tạm {removed}")

    print("=== BƯỚC 2: NEAR-DUP (MinHash/LSH, thr=0.93) ===")
    print(f"đầu vào                   : {n_in}")
    print(f"loại near-dup             : {removed}")
    print(f"còn lại sau bước 2        : {len(kept)}")

    with (OUT / "step2.tsv").open("w", encoding="utf-8") as f:
        for en, vi in kept:
            f.write(en + "\t" + vi + "\n")
    print(f"đã lưu {OUT/'step2.tsv'}")


if __name__ == "__main__":
    main()
