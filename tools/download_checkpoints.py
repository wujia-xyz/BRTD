#!/usr/bin/env python3
"""Download the fixed BRTD inference checkpoints and verify their SHA-256."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile
import urllib.request


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(os.environ.get('BRTD_CHECKPOINTS', ROOT / 'resources/checkpoints')))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--measured', action='store_true',
                        help='Retrieve the 64-view measured-data model and shared conditioner.')
    args = parser.parse_args()
    filename = 'measurement_manifest.json' if args.measured else 'checkpoint_manifest.json'
    manifest = json.loads((ROOT / 'resources' / filename).read_text(encoding='utf-8'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for entry in manifest['files']:
        target = args.output_dir / entry['filename']
        if target.exists():
            if target.stat().st_size != entry['bytes'] or digest(target) != entry['sha256']:
                raise ValueError(f'Checkpoint mismatch: {target}; existing file was preserved.')
            print(f'Verified {target.name}', flush=True)
            continue
        if args.check_only:
            raise FileNotFoundError(target)
        print(f'Downloading {target.name} ({entry["bytes"] / 1e6:.1f} MB)', flush=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=args.output_dir, suffix='.part', delete=False) as stream:
                temporary = Path(stream.name)
                request = urllib.request.Request(entry['url'], headers={'User-Agent': 'BRTD-checkpoints/2.0'})
                with urllib.request.urlopen(request, timeout=60) as response:
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
            if temporary.stat().st_size != entry['bytes'] or digest(temporary) != entry['sha256']:
                raise ValueError(f'Download failed integrity verification: {target.name}')
            temporary.replace(target)
            print(f'Verified {target.name}', flush=True)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
