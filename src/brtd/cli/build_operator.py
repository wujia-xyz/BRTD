"""Build the matched matrix from the unchanged native pixel-impulse responses."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import scipy.sparse as sp
import torch
from fdps_scheme_b.radon64 import create_radon64
from ..operator import DEFAULT

@torch.no_grad()
def build(output, batch=128, limit=512*512):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    native = create_radon64('cuda')
    start = time.perf_counter()
    counts, columns, values = [], [], []
    nnz = 0
    for first in range(0, limit, batch):
        size = min(batch, limit-first)
        impulses = torch.zeros((size, 1, 512, 512), device='cuda')
        impulses.view(size, -1)[torch.arange(size, device='cuda'),
                                 torch.arange(first, first+size, device='cuda')] = 1.
        projections = native.forward(impulses).reshape(size, -1)
        idx = projections.nonzero()
        counts.append(torch.bincount(idx[:, 0], minlength=size).cpu().numpy())
        columns.append(idx[:, 1].to(torch.int32).cpu().numpy())
        values.append(projections[idx[:, 0], idx[:, 1]].cpu().numpy())
        nnz += idx.shape[0]
        if first == 0 or (first // batch + 1) % 128 == 0:
            print(f'{first+size}/{limit}; nnz={nnz}; {time.perf_counter()-start:.2f}s', flush=True)
    indptr = np.r_[0, np.cumsum(np.concatenate(counts))].astype(np.int32)
    at = sp.csr_matrix((np.concatenate(values), np.concatenate(columns), indptr),
                       shape=(limit, 64*736))
    sp.save_npz(output, at, compressed=False)
    info = {'shape_transpose':list(at.shape), 'nnz':int(at.nnz),
            'seconds':time.perf_counter()-start, 'construction':'native pixel impulses; no thresholding',
            'native_measurement_generation_changed':False, 'torch':torch.__version__,
            'gpu':torch.cuda.get_device_name(), 'complete':limit==512*512}
    output.with_suffix('.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default=str(DEFAULT))
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--limit', type=int, default=512*512)
    args = p.parse_args()
    torch.set_num_threads(4)
    build(args.output, args.batch, args.limit)

if __name__ == '__main__':
    main()
