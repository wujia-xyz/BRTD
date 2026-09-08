"""Full fixed-protocol evaluation of bounded residual transport and controls."""
from ..paths import MANIFESTS, CODE
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import json
import time

import numpy as np
import torch

from ..data import image
from ..reconstruction import BRTD, BRTDConfig
from ..solvers import cgme
from ..transport import shrink
from ..metrics import metrics, sha256
from ..operator import DEFAULT


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-manifest',default=str(MANIFESTS/'data_manifest_all.json'))
    p.add_argument('--dataset',default='all')
    p.add_argument('--output',required=True)
    p.add_argument('--save-indices',nargs='*',type=int,default=[])
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.csv').exists():raise FileExistsError(out)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    rows=json.loads(Path(args.data_manifest).read_text())['rows']
    rows=[{k:r[k] for k in ['dataset','patient','path','seed']} for r in rows if args.dataset=='all' or r['dataset']==args.dataset]
    cfg=BRTDConfig();solver=BRTD(config=cfg)
    methods=['LEARN-FBP','LEARN+CGME128','LEARN+CGME256','BRTD','BRTD-p1','BRTD-half','BRTD-unbounded','BRTD-one-step']
    (out/'manifest.json').write_text(json.dumps({'args':vars(args),'inputs':rows,'methods':methods,
        'config':asdict(cfg),'weights':solver.weights,'initializer_sha256':sha256(solver.initializer_path),
        'operator_sha256':sha256(DEFAULT),'protocol':'BRTD_PROTOCOL_v2.json',
        'linear_solver_numerics':'float64 fixed-order segmented sparse sums; returned images float32',
        'code_sha256':{f:sha256(CODE/f) for f in ['reconstruction.py','cli/evaluate.py','reconstruction.py','bridge.py','solvers.py','transport.py','operator.py']},
        'timing':'includes FBP, initializer, condition, bridge, anchor and null-residual projections as needed; excludes model/input loading and simulation',
        'gpu':torch.cuda.get_device_name()},indent=2))
    results=[]
    def timed(fn):
        torch.cuda.synchronize();start=time.perf_counter();value=fn();torch.cuda.synchronize()
        return value,time.perf_counter()-start
    with open(out/'metrics.csv','w',newline='') as stream:
        writer=None
        for i,row in enumerate(rows):
            truth=image(row['path'])[None].cuda();y=solver.native.forward(truth)
            b,t_fbp=timed(lambda:solver.native.backward(solver.native.filter_sinogram(y)))
            u,t_init=timed(lambda:solver.initializer(b,y))
            def condition():
                low,detail=solver.dwt(b);return solver.high(solver.idwt((torch.zeros_like(low),detail)))
            c,t_condition=timed(condition)
            h,t_proposal=timed(lambda:solver.proposal(y,b,u,c,row['seed']))
            h1,t_one=timed(lambda:solver.proposal(y,b,u,c,row['seed'],horizon=1))
            anchor,t_anchor=timed(lambda:cgme(u,y,solver.operator,cfg.projection_steps))
            longer,t_long=timed(lambda:cgme(u,y,solver.operator,2*cfg.projection_steps))
            delta,t_delta=timed(lambda:solver.null_residual(u,h))
            delta1,t_delta1=timed(lambda:solver.null_residual(u,h1))
            update,gain,rms=shrink(delta,cfg.radius_rms,2.)
            update1,gain1,_=shrink(delta,cfg.radius_rms,1.)
            short,gain_short,_=shrink(delta1,cfg.radius_rms,2.)
            candidates={'LEARN-FBP':u,'LEARN+CGME128':anchor,'LEARN+CGME256':longer,
                'BRTD':anchor+update,'BRTD-p1':anchor+update1,'BRTD-half':anchor+.5*delta,
                'BRTD-unbounded':anchor+delta,'BRTD-one-step':anchor+short}
            base_seconds=t_fbp+t_init
            common=base_seconds+t_condition+t_proposal+t_anchor+t_delta
            timings={m:common for m in methods}
            timings.update({'LEARN-FBP':base_seconds,'LEARN+CGME128':base_seconds+t_anchor,
                            'LEARN+CGME256':base_seconds+t_long,
                            'BRTD-one-step':base_seconds+t_condition+t_one+t_anchor+t_delta1})
            for method,x in candidates.items():
                rec={**row,'method':method,**metrics(x,truth),'seconds':timings[method],
                    'relative_projection_residual':float((solver.native.forward(x)-y).norm()/y.norm()),
                    'gain_p2':gain,'gain_p1':gain1,'gain_one_step':gain_short,
                    'proposal_null_rms':rms,'correction_rms':float((x-anchor).double().square().mean().sqrt())}
                if writer is None:writer=csv.DictWriter(stream,fieldnames=list(rec));writer.writeheader()
                writer.writerow(rec);stream.flush();results.append(rec)
            if i in args.save_indices:
                images={'reference':truth,'FBP':b,'proposal':h,**candidates}
                np.savez_compressed(out/f'example_{i:04d}.npz',**{k:v.cpu().numpy().squeeze() for k,v in images.items()})
            br=next(r for r in results[-len(methods):] if r['method']=='BRTD')
            print(f"{i+1}/{len(rows)} {row['dataset']} {row['patient']} BRTD: {br['psnr']:.5f} {br['ssim']:.7f}; gain={gain:.4f}",flush=True)
    summary={}
    for dataset in sorted(set(r['dataset'] for r in results)):
        summary[dataset]={}
        for method in methods:
            mr=[r for r in results if r['dataset']==dataset and r['method']==method]
            summary[dataset][method]={'n':len(mr),**{k:float(np.mean([r[k] for r in mr])) for k in ['psnr','ssim','mse','seconds','relative_projection_residual']}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
