"""Reconstruct a stored normalized 64-view sinogram with frozen BRTD."""

from dataclasses import asdict
from pathlib import Path
import argparse
import json
import time

import numpy as np
import torch

from ..reconstruction import BRTD, BRTDConfig
from ..metrics import sha256


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sinogram',required=True,help='Float32 .npy in the original normalized line-integral units.')
    parser.add_argument('--output',required=True,help='Fresh output .npy path.')
    parser.add_argument('--seed',type=int,default=20260907)
    args=parser.parse_args();source=Path(args.sinogram);out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    array=np.load(source,allow_pickle=False).astype(np.float32)
    if array.shape==(64,736):array=array[None,None]
    elif array.shape==(1,64,736):array=array[None]
    if array.shape!=(1,1,64,736):raise ValueError(f'Unexpected sinogram dimensions: {array.shape}')
    if not np.isfinite(array).all():raise ValueError('Sinogram contains non-finite values.')
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    cfg=BRTDConfig();solver=BRTD(config=cfg)
    y=torch.from_numpy(array).cuda()
    torch.cuda.synchronize();start=time.perf_counter()
    reconstruction=solver(y,seed=args.seed)
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('wb') as stream:np.save(stream,reconstruction.cpu().numpy().squeeze())
    record={'method':'BRTD','config':asdict(cfg),'input':str(source.resolve()),
            'input_sha256':sha256(source),'output':str(out.resolve()),'output_sha256':sha256(out),
            'seed':args.seed,'seconds':seconds,'weights':solver.weights,
            'relative_projection_residual':float((solver.native.forward(reconstruction)-y).norm()/y.norm()),
            'reference_image_supplied_to_reconstructor':False,
            'numerics':'float64 fixed-order linear solves; float32 neural predictions and saved image'}
    out.with_suffix('.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
