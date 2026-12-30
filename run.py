#!/usr/bin/env python3
"""One entrypoint for the active BRTD project; usable from any working directory."""
from pathlib import Path
import argparse
import runpy
import sys

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    'reconstruct': 'reconstruct',
    'measured': 'measured',
    'evaluate': 'evaluate',
    'compare-networks': 'compare_networks',
    'compare-resshift': 'compare_resshift',
    'aggregate': 'aggregate',
    'repeat': 'repeat',
    'validate-operator': 'validate_operator',
    'check-theory': 'check_theory',
    'build-operator': 'build_operator',
    'download-lidc': 'download_lidc',
    'prepare-lidc': 'prepare_lidc',
}
PAPER_COMMANDS = {name: script for name, script in
    {'figures': 'build_brtd_assets.py', 'package': 'package_brtd.py', 'audit-paper': 'audit_manuscript.py'}.items()
    if (ROOT / 'paper/source' / script).is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=[*COMMANDS, *PAPER_COMMANDS])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'src'))
    sys.argv = [str(ROOT / 'run.py') + ' ' + args.command, *args.arguments]
    if args.command in PAPER_COMMANDS:
        runpy.run_path(str(ROOT / 'paper/source' / PAPER_COMMANDS[args.command]), run_name='__main__')
    else:
        runpy.run_module('brtd.cli.' + COMMANDS[args.command], run_name='__main__')


if __name__ == '__main__':
    main()
