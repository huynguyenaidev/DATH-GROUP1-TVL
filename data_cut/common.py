"""Shared paths, input validation and alignment-score provenance for data_cut pipeline."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

# Fix Intel OpenMP duplicate library conflict on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Đảm bảo in tiếng Việt trên console Windows không bị lỗi UnicodeEncodeError (cp1252)
if sys.platform == "win32":
    try:
        if sys.stdout and hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if sys.stderr and hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-dir', help='Original IWSLT directory (default: data/iwslt15_en_vi or DATH_DATA_DIR)')
    parser.add_argument('--output-dir', help='Output directory for intermediates/final (default: data_cut or DATH_CUT_DIR)')
    return parser


def resolve_paths(args=None):
    data_dir = getattr(args, 'data_dir', None) if args is not None else None
    output_dir = getattr(args, 'output_dir', None) if args is not None else None

    source = Path(data_dir or os.environ.get('DATH_DATA_DIR')
                  or PROJECT_ROOT / 'data' / 'iwslt15_en_vi').expanduser().resolve()
    output = Path(output_dir or os.environ.get('DATH_CUT_DIR')
                  or PROJECT_ROOT / 'data_cut').expanduser().resolve()
    if source == output or source == output / 'final':
        raise ValueError('Output would overwrite the source training data; choose another output-dir')
    output.mkdir(parents=True, exist_ok=True)
    return source, output


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def read_tsv(path, columns=2):
    rows = []
    with Path(path).open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.rstrip('\r\n').split('\t')
            if len(parts) != columns or any(not part.strip() for part in parts):
                raise ValueError(f'{path}:{line_number}: expected {columns} non-empty TSV columns')
            rows.append(tuple(parts))
    if not rows:
        raise ValueError(f'{path} is empty; check the previous pipeline step')
    return rows


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def record_score_provenance(output, count, input_sha256=None):
    current_input = sha256_file(output / 'step45.tsv')
    if input_sha256 is not None and current_input != input_sha256:
        raise ValueError('Alignment input changed during encoding; rerun step3_encode')
    metadata = {
        'input_sha256': current_input,
        'scores_sha256': sha256_file(output / 'step3_scores.npy'),
        'row_count': count,
        'model': 'sentence-transformers/LaBSE',
    }
    (output / 'step3_scores.meta.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8')


def verify_score_provenance(output):
    metadata_path = output / 'step3_scores.meta.json'
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if (metadata.get('input_sha256') != sha256_file(output / 'step45.tsv')
            or metadata.get('scores_sha256') != sha256_file(output / 'step3_scores.npy')):
        raise ValueError('Alignment inputs/scores changed. Rerun step3_encode before applying scores.')
    return metadata
