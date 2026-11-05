"""Bước 2: loại near-duplicate bằng MinHash + MinHashLSH (datasketch).

Shingle = 3-gram token của cả hai vế EN+VI (near-dup = cả cặp giống nhau).
Ngưỡng Jaccard 0.93; giữ 1 đại diện đầu tiên mỗi cụm (greedy theo thứ tự).
"""
import sys
from pathlib import Path

# Thêm thư mục chứa script vào sys.path để import common dù chạy ở đâu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_parser, resolve_paths

from datasketch import MinHash, MinHashLSH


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


def run_step2(out_dir: Path, threshold: float = 0.93, num_perm: int = 128):
    out_dir = Path(out_dir)
    in_file = out_dir / "step1.tsv"
    if not in_file.is_file():
        raise FileNotFoundError(f"Missing input file: {in_file}. Run step0_1 first.")

    pairs = []
    with in_file.open(encoding="utf-8") as f:
        for line in f:
            en, vi = line.rstrip("\n").split("\t")
            pairs.append((en, vi))
    n_in = len(pairs)

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept = []
    kept_mh = {}
    removed = 0
    for idx, (en, vi) in enumerate(pairs):
        m = MinHash(num_perm=num_perm)
        for sh in shingles(en, vi):
            m.update(sh.encode("utf-8"))
        dup = False
        for cand in lsh.query(m):
            if m.jaccard(kept_mh[cand]) >= threshold:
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

    print(f"=== BƯỚC 2: NEAR-DUP (MinHash/LSH, thr={threshold}) ===")
    print(f"đầu vào                   : {n_in}")
    print(f"loại near-dup             : {removed}")
    print(f"còn lại sau bước 2        : {len(kept)}")

    out_file = out_dir / "step2.tsv"
    with out_file.open("w", encoding="utf-8") as f:
        for en, vi in kept:
            f.write(en + "\t" + vi + "\n")
    print(f"đã lưu {out_file} ({len(kept)} cặp)")
    return len(kept)


def main(argv=None):
    parser = build_parser("Bước 2: loại near-duplicate bằng MinHash + MinHashLSH.")
    parser.add_argument("--threshold", type=float, default=0.93, help="Ngưỡng Jaccard (mặc định 0.93)")
    parser.add_argument("--num-perm", type=int, default=128, help="Số permutation MinHash (mặc định 128)")
    args = parser.parse_args(argv)
    _, out_dir = resolve_paths(args)
    run_step2(out_dir, threshold=args.threshold, num_perm=args.num_perm)


if __name__ == "__main__":
    main()
