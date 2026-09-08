"""Independent sampling repetitions of the frozen confirmation experiment."""
from ..paths import MANIFESTS, CONFIGS, RUNS as STUDY, CODE
from pathlib import Path
import csv
import json
import time
import argparse

import numpy as np
import torch

from ..reconstruction import BRTD
from ..data import image
from ..metrics import metrics, sha256


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify-only',action='store_true');parser.add_argument('--output',required=True);args=parser.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.csv').exists():raise FileExistsError(out)
    inputs=json.loads((MANIFESTS/'data_manifest_lodopab_confirmation.json').read_text())['rows']
    solver=BRTD();seeds=[19,123];results=[]
    manifest={'inputs':inputs,'base_seeds':seeds,'primary_protocol':str(CONFIGS/'BRTD_PROTOCOL_v2.json'),
        'new_parameter_selection':False,'neural_weights':solver.weights,
        'code_sha256':{f:sha256(CODE/f) for f in ['cli/repeat.py','reconstruction.py','reconstruction.py','transport.py','bridge.py','operator.py']}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    # Verify the public measurement-only interface against an audited primary output.
    truth=image(inputs[0]['path'])[None].cuda();y=solver.native.forward(truth)
    result=solver(y,inputs[0]['seed']).cpu().numpy().squeeze()
    reference=np.load(STUDY/'brtd_confirmation_v2/example_0000.npz')['BRTD']
    error=float(np.max(np.abs(result-reference)))
    assert error<5e-6,error
    (out/'public_interface_equivalence.json').write_text(json.dumps({'maximum_absolute_difference':error,'input':'measured sinogram only','primary_case':inputs[0]},indent=2))
    print('Public interface maximum absolute difference:',error,flush=True)
    if args.verify_only:return
    with open(out/'metrics.csv','w',newline='') as stream:
        writer=None
        for i,row in enumerate(inputs):
            truth=image(row['path'])[None].cuda();y=solver.native.forward(truth)
            for seed in seeds:
                torch.cuda.synchronize();start=time.perf_counter();recon=solver(y,seed+i);torch.cuda.synchronize()
                rec={'dataset':row['dataset'],'patient':row['patient'],'path':row['path'],
                     'base_seed':seed,'case_seed':seed+i,'method':'BRTD',**metrics(recon,truth),
                     'seconds':time.perf_counter()-start,'relative_projection_residual':float((solver.native.forward(recon)-y).norm()/y.norm())}
                if writer is None:writer=csv.DictWriter(stream,fieldnames=list(rec));writer.writeheader()
                writer.writerow(rec);stream.flush();results.append(rec)
            print(f'{i+1}/{len(inputs)} completed both seeds',flush=True)
    summary={str(seed):{'n':len(inputs),**{k:float(np.mean([r[k] for r in results if r['base_seed']==seed])) for k in ['psnr','ssim','mse','seconds']}} for seed in seeds}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
