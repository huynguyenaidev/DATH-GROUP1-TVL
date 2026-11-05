"""Bước 0 + Bước 1 của pipeline cắt data: baseline stats + exact dedup.

In số lượng còn lại sau mỗi bước. Lưu intermediate dạng TSV (en\tvi) để chain bước sau.
"""
import re
import sys
import unicodedata
from pathlib import Path

# Thêm thư mục chứa script vào sys.path để import common dù chạy ở đâu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_parser, resolve_paths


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


def run_step0_1(src_dir: Path, out_dir: Path):
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_en_path = src_dir / "train.en"
    src_vi_path = src_dir / "train.vi"
    if not src_en_path.is_file() or not src_vi_path.is_file():
        raise FileNotFoundError(f"Missing train.en or train.vi in {src_dir}")

    with src_en_path.open(encoding="utf-8") as f:
        en_lines = [l.strip() for l in f]
    with src_vi_path.open(encoding="utf-8") as f:
        vi_lines = [l.strip() for l in f]
    assert len(en_lines) == len(vi_lines), f"Mismatched lines: {len(en_lines)} vs {len(vi_lines)}"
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
    print(f"[info] cặp one-sided conflict (cùng EN nhiều VI hoặc ngược lại): {one_sided}  (chưa loại, giữ lại)")

    out_file = out_dir / "step1.tsv"
    with out_file.open("w", encoding="utf-8") as f:
        for en, vi in kept:
            f.write(en.replace("\t", " ") + "\t" + vi.replace("\t", " ") + "\n")
    print(f"đã lưu {out_file} ({n1} cặp)")
    return n1


def main(argv=None):
    parser = build_parser("Bước 0 + Bước 1: baseline stats + exact dedup.")
    args = parser.parse_args(argv)
    src_dir, out_dir = resolve_paths(args)
    run_step0_1(src_dir, out_dir)


if __name__ == "__main__":
    main()
