"""Fixed-order, float64 sparse products for reproducible CT linear solves.

The coefficients are the same native pixel-impulse matrix. Segmented sums
avoid vendor sparse-multiply accumulation variability in near-singular CG
iterations. Neural inference and the original measurement simulation remain
float32. This implementation supports the batch-one reconstruction contract.
"""
import numpy as np
import scipy.sparse as sp
import torch
import os
from pathlib import Path

from .paths import DATA

DEFAULT = Path(os.environ.get('BRTD_OPERATOR', DATA / 'operators/native64_transpose.npz')).resolve()


class StableMatchedOperator:
    compute_dtype=torch.float64

    def __init__(self,path=DEFAULT,device='cuda'):
        transpose=sp.load_npz(path).tocsr()
        forward=transpose.transpose().tocsr()
        def prepare(matrix):
            return (torch.tensor(matrix.data.astype(np.float64),device=device),
                    torch.tensor(matrix.indices.astype(np.int64),device=device),
                    torch.tensor(matrix.indptr.astype(np.int64),device=device))
        self.a=prepare(forward);self.at=prepare(transpose)

    def mv(self,matrix,x):
        if x.shape[0]!=1:
            raise ValueError('Stable operator requires batch size one.')
        values,columns,offsets=matrix
        product=values*x.to(self.compute_dtype).flatten()[columns]
        return torch.segment_reduce(product,'sum',offsets=offsets,unsafe=True)

    def forward(self,x):
        return self.mv(self.a,x).reshape(1,1,64,736)

    def transpose(self,y):
        return self.mv(self.at,y).reshape(1,1,512,512)
