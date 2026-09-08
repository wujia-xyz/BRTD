"""Independent baselines and MCRD on two frozen CT cohorts."""
from ..paths import MANIFESTS, CODE
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from pytorch_wavelets import DWTForward,DWTInverse

from fdps_scheme_b.radon64 import create_radon64,project_and_fbp
from ..data import image
from ..comparison_models import load
from ..metrics import metrics,sha256
from ..models import load_models
from ..sampler import SamplerConfig,sample
from ..baseline_controls import sample_variant


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['AAPM2016','TCIA-LDCT2020','LoDoPaB-LIDC','LoDoPaB-LIDC-confirm','all'],default='all')
    p.add_argument('--data-manifest',default=str(MANIFESTS/'data_manifest_mayo_tcia.json'))
    p.add_argument('--methods',nargs='+',default=['FBP','FBPConvNet','NAFNet','LEARN-FBP'])
    p.add_argument('--pilot',action='store_true',help='Eight original training-patient cases, not a test selection sweep')
    p.add_argument('--output',required=True)
    p.add_argument('--save-images',action='store_true')
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.csv').exists():raise FileExistsError('Choose a fresh run directory.')
    source=json.loads(Path(args.data_manifest).read_text())
    if args.pilot:
        dev=json.loads((MANIFESTS/'development.json').read_text())
        rows=[{'dataset':'development','patient':Path(path).name.split('_')[0],'index':i,'seed':20260907+i,'path':path} for i,path in enumerate(dev['paths'])]
    else:rows=[r for r in source['rows'] if args.dataset=='all' or r['dataset']==args.dataset]
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    radon=create_radon64('cuda');nets={};weights={}
    for name in args.methods:
        if name in ['FBPConvNet','NAFNet','LEARN-FBP']:
            net,path=load(name,radon);nets[name]=net;weights[name]={'path':str(path),'sha256':sha256(path)}
    needs_prior=any(name in ['StateDC','MCRD','CleanDC-unscaled'] for name in args.methods)
    if needs_prior:
        prior,hf,weights['prior']=load_models('cuda')
        dwt=DWTForward(J=1,mode='zero',wave='db1').cuda();idwt=DWTInverse(mode='zero',wave='db1').cuda()
    (out/'manifest.json').write_text(json.dumps({'args':vars(args),'inputs':rows,'weights':weights,'data_contract':source['protocol'],'normalization':source['normalization'],'timing':'seconds includes FBP and method-specific condition preparation; excludes data reading, model loading and synthetic measurement generation. update_seconds is the network/sampling part.','gpu':torch.cuda.get_device_name(),'code_sha256':{f:sha256(CODE/f) for f in ['cli/compare_networks.py','comparison_models.py','data.py']}},indent=2))
    results=[]
    with torch.no_grad(),open(out/'metrics.csv','w',newline='') as stream:
        writer=None
        for count,row in enumerate(rows):
            truth=image(row['path'])[None].cuda();y=radon.forward(truth)
            torch.cuda.synchronize();fbp_start=time.perf_counter()
            fbp=radon.backward(radon.filter_sinogram(y))
            torch.cuda.synchronize();fbp_seconds=time.perf_counter()-fbp_start
            condition_seconds=0.
            if needs_prior:
                start_condition=time.perf_counter()
                low,detail=dwt(fbp);condition=hf(idwt((torch.zeros_like(low),detail)))
                torch.cuda.synchronize();condition_seconds=time.perf_counter()-start_condition
            case_images={'reference':truth,'FBP':fbp}
            for method in args.methods:
                torch.manual_seed(row['seed']);torch.cuda.manual_seed_all(row['seed'])
                torch.cuda.synchronize();start=time.perf_counter()
                if method=='FBP':recon=fbp
                elif method=='LEARN-FBP':recon=nets[method](fbp,y)
                elif method in nets:recon=nets[method](fbp)
                elif method in ['MCRD','StateDC']:
                    recon=sample(prior,condition,fbp,y,radon,SamplerConfig(),'bridge_no_final' if method=='MCRD' else 'legacy',row['seed'])[0]
                elif method=='CleanDC-unscaled':recon=sample_variant(prior,condition,fbp,y,radon,SamplerConfig(),'clean_unscaled',row['seed'])
                else:raise ValueError(method)
                torch.cuda.synchronize();update_seconds=time.perf_counter()-start
                seconds=fbp_seconds+(0. if method=='FBP' else update_seconds)
                if method in ['MCRD','StateDC','CleanDC-unscaled']:seconds+=condition_seconds
                result={**row,'method':method,**metrics(recon,truth),'seconds':seconds,'update_seconds':update_seconds,'relative_projection_residual':float((radon.forward(recon)-y).norm()/y.norm())}
                if writer is None:writer=csv.DictWriter(stream,fieldnames=list(result));writer.writeheader()
                writer.writerow(result);stream.flush();results.append(result)
                if args.save_images:case_images[method]=recon
                print(f"{count+1}/{len(rows)} {row['dataset']} {row['patient']} {method}: {result['psnr']:.4f} {result['ssim']:.6f}",flush=True)
            if args.save_images:
                np.savez_compressed(out/f'example_{count:04d}.npz',**{k:v.cpu().numpy().squeeze() for k,v in case_images.items()})
    summary={}
    for dataset in sorted(set(r['dataset'] for r in results)):
        summary[dataset]={}
        for method in args.methods:
            selected=[r for r in results if r['dataset']==dataset and r['method']==method]
            summary[dataset][method]={'n':len(selected),**{k:float(np.mean([r[k] for r in selected])) for k in ['psnr','ssim','mse','seconds','relative_projection_residual']}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
