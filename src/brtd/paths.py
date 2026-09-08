"""Project locations and resolution of immutable historical data identifiers."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
RESOURCE_ROOT = Path(os.environ.get('BRTD_RESOURCE_ROOT', ROOT.parent)).resolve()
RUNTIME = ROOT / 'resources/runtime'
CHECKPOINTS = Path(os.environ.get('BRTD_CHECKPOINTS', ROOT / 'resources/checkpoints')).resolve()
DATA = ROOT / 'data'
EXTERNAL_DATA = Path(os.environ.get('BRTD_DATA_ROOT', ROOT / 'datasets')).resolve()
MANIFESTS = Path(os.environ.get('BRTD_MANIFESTS',
    DATA / 'manifests' if (DATA / 'manifests/data_manifest_all.json').is_file()
    else ROOT / 'benchmarks/manifests')).resolve()
CONFIGS = Path(os.environ.get('BRTD_PROTOCOLS',
    ROOT / 'configs' if (ROOT / 'configs/BRTD_PROTOCOL_v2.json').is_file()
    else ROOT / 'benchmarks/protocol')).resolve()
RUNS = Path(os.environ.get('BRTD_RUNS',
    ROOT / 'results/frozen' if (ROOT / 'results/frozen/brtd_aapm_v2/metrics.csv').is_file()
    else ROOT / 'benchmarks/frozen')).resolve()
AGGREGATE = ROOT / 'results/aggregate'
CHECKS = ROOT / 'results/checks'
VENDOR = ROOT / 'third_party/vendor_deps'
CODE = Path(__file__).parent

# Prefer the isolated frozen runtime; comparison-library roots remain external.
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))
if str(RESOURCE_ROOT) not in sys.path:
    sys.path.append(str(RESOURCE_ROOT))

def input_path(value):
    path = Path(value)
    text = path.as_posix()
    if not path.is_absolute():
        if text.startswith(('aapm/', 'tcia/')):
            return EXTERNAL_DATA / path
        if text.startswith('data/'):
            return ROOT / path
    mappings = {
        'lodopab_images': DATA / 'prepared/lidc_retrospective',
        'lodopab_validation_images': DATA / 'prepared/lidc_confirmation',
        'lodopab_download': DATA / 'downloads/lidc_retrospective',
        'lodopab_validation_download': DATA / 'downloads/lidc_confirmation',
    }
    for old, target in mappings.items():
        marker = '/comparative_study/' + old + '/'
        if marker in text:
            return target / text.split(marker, 1)[1]
    return path
