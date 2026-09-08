"""Run the supplied ResShift core with its saved training configuration.

This worker isolates ResShift's top-level module names and avoids importing
training/data-loader entrypoints. Its posterior sampler and VQ encoder/decoder
are unchanged. All inference tensors are required by the original reload helper.
"""
from ..paths import RESOURCE_ROOT, MANIFESTS, VENDOR
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import sys
import time

PROJECT=RESOURCE_ROOT
LIB=PROJECT/'对比/ResShift-journal'

sys.path.insert(0,str(VENDOR))
sys.path.insert(0,str(LIB))

import numpy as np
import torch
from omegaconf import OmegaConf
from utils.util_common import instantiate_from_config
from utils.util_net import reload_model
from skimage.metrics import peak_signal_noise_ratio,structural_similarity

sys.path.append(str(PROJECT))
from ..data import image
from fdps_scheme_b.radon64 import create_radon64


EXPERIMENTS={
 'k2':LIB/'experiments/ct_restoration_v1/2025-12-09-00-12',
 'k01':LIB/'experiments/2025-12-10-14-11',
}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def load_model(experiment):
    root=EXPERIMENTS[experiment]
    prefix=(root/'training.log').read_text().split('Number of parameters:')[0]
    cfg=OmegaConf.create(prefix)
    checkpoints=list((root/'ema_ckpts').glob('*.pth'))
    ckpt=max(checkpoints,key=lambda p:int(re.search(r'(\d+)\.pth$',p.name).group(1)))
    cfg.model.ckpt_path=str(ckpt)
    cfg.autoencoder.ckpt_path=str(LIB/'weights/autoencoder_vq_f4.pth')
    diffusion=instantiate_from_config(cfg.diffusion)
    model=instantiate_from_config(cfg.model).cuda().eval()
    state=torch.load(ckpt,map_location='cpu',weights_only=False)
    reload_model(model,state.get('state_dict',state))
    autoencoder=instantiate_from_config(cfg.autoencoder).cuda().eval()
    state=torch.load(cfg.autoencoder.ckpt_path,map_location='cpu',weights_only=False)
    reload_model(autoencoder,state.get('state_dict',state))
    return model,autoencoder,diffusion,cfg,ckpt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',choices=list(EXPERIMENTS),required=True)
    p.add_argument('--data-manifest',default=str(MANIFESTS/'data_manifest_all.json'))
    p.add_argument('--dataset',default='all')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--output',required=True)
    p.add_argument('--save-images',action='store_true')
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.csv').exists():raise FileExistsError('Choose a fresh output.')
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    model,autoencoder,diffusion,cfg,ckpt=load_model(args.experiment)
    if args.pilot:
        paths=json.loads((MANIFESTS/'development.json').read_text())['paths']
        inputs=[{'dataset':'development','patient':Path(path).name.split('_')[0],'path':path,'index':i,'seed':20260907+i} for i,path in enumerate(paths)]
    else:
        inputs=json.loads(Path(args.data_manifest).read_text())['rows']
        inputs=[r for r in inputs if args.dataset=='all' or r['dataset']==args.dataset]
    record={'args':vars(args),'config':OmegaConf.to_container(cfg,resolve=True),'checkpoint':str(ckpt),
            'checkpoint_sha256':sha(ckpt),'autoencoder_sha256':sha(cfg.autoencoder.ckpt_path),
            'inputs':inputs,'input_transform':'replicate grayscale into 3 channels; 2*FBP-1',
            'output_transform':'original sample_func clamp[-1,1], then first channel mapped by .5*x+.5',
            'training_log':str(EXPERIMENTS[args.experiment]/'training.log'),
            'timing':'includes FBP, latent encoding, diffusion, decoding; excludes data/model loading and synthetic measurement generation'}
    (out/'manifest.json').write_text(json.dumps(record,indent=2))
    radon=create_radon64('cuda');results=[]
    with torch.no_grad(),open(out/'metrics.csv','w',newline='') as stream:
        writer=None
        for count,row in enumerate(inputs):
            truth=image(row['path'])[None].cuda();y=radon.forward(truth)
            torch.cuda.synchronize();start=time.perf_counter()
            fbp=radon.backward(radon.filter_sinogram(y));lq=2*fbp.repeat(1,3,1,1)-1
            torch.manual_seed(row['seed']);torch.cuda.manual_seed_all(row['seed'])
            with torch.autocast('cuda',enabled=True):
                pred=diffusion.p_sample_loop(y=lq,model=model,first_stage_model=autoencoder,noise=None,
                         noise_repeat=False,clip_denoised=False,model_kwargs={'lq':lq},progress=False)
            recon=pred.clamp(-1,1)[:,0:1].float()*.5+.5
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            if args.save_images:
                np.save(out/f'example_{count:04d}.npy',recon.cpu().numpy().squeeze())
            ref=truth.cpu().numpy().squeeze();est=recon.cpu().numpy().squeeze();dr=float(ref.max()-ref.min())
            result={**row,'method':'ResShift','psnr':float(peak_signal_noise_ratio(ref,est,data_range=dr)),
                    'ssim':float(structural_similarity(ref,est,data_range=dr)),'mse':float(np.mean((ref.astype(np.float64)-est)**2)),
                    'seconds':seconds,'relative_projection_residual':float((radon.forward(recon)-y).norm()/y.norm())}
            if writer is None:writer=csv.DictWriter(stream,fieldnames=list(result));writer.writeheader()
            writer.writerow(result);stream.flush();results.append(result)
            print(f"{count+1}/{len(inputs)} {row['dataset']} {row['patient']} ResShift: {result['psnr']:.4f} {result['ssim']:.6f} {seconds:.3f}s",flush=True)
    summary={}
    for dataset in sorted(set(r['dataset'] for r in results)):
        rows=[r for r in results if r['dataset']==dataset]
        summary[dataset]={'n':len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in ['psnr','ssim','mse','seconds','relative_projection_residual']}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
