"""Map a prespecified LIDC-derived subset to the shared CT intensity/grid units."""
from ..paths import ROOT, DATA, MANIFESTS, VENDOR, input_path
from pathlib import Path
import hashlib
import json
import sys
import argparse

sys.path.insert(0,str(VENDOR))

import h5py
import numpy as np
import torch
import torch.nn.functional as F




def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['test','validation'],default='test');args=p.parse_args()
    split=args.split
    download=DATA/'downloads'/('lidc_retrospective' if split=='test' else 'lidc_confirmation')
    dest=DATA/'prepared'/('lidc_retrospective' if split=='test' else 'lidc_confirmation')
    if dest.exists() and any(dest.iterdir()):raise FileExistsError(dest)
    dest.mkdir(parents=True,exist_ok=True)
    source=json.loads((download/'download_manifest.json').read_text())
    patients=np.loadtxt(download/f'patient_ids_rand_{split}.csv',dtype=int,delimiter=',').reshape(-1)
    assert len(patients)==(3553 if split=='test' else 3522)
    dataset='LoDoPaB-LIDC' if split=='test' else 'LoDoPaB-LIDC-confirm'
    mu_water=20.;mu_air=.02;mu_max=3071*(mu_water-mu_air)/1000+mu_water
    rows=[]
    for file_index,member in enumerate(source['members']):
        path=input_path(member['file'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==member['sha256']
        with h5py.File(path,'r') as f:
            data=f['data'];assert data.shape==(128,362,362)
            for local in range(128):
                index=file_index*128+local
                attenuation=torch.from_numpy(data[local].astype(np.float32))[None,None]
                attenuation=F.interpolate(attenuation,size=(512,512),mode='bilinear',align_corners=False)
                hu=(attenuation[0,0].numpy()*mu_max-mu_water)/(mu_water-mu_air)*1000
                image=hu+1024.;image[image>2500]=0.;image=image/2500.
                assert np.isfinite(image).all() and float(image.max()-image.min())>0
                output=dest/f'{split}_{index:04d}.npy';np.save(output,image.astype(np.float32))
                rows.append({'dataset':dataset,'patient':f'LoDoPaB-p{patients[index]}','index':index,
                             'seed':(20460907 if split=='test' else 30460907)+index,'path':output.relative_to(ROOT).as_posix(),'sop_uid':'',
                             'thickness':'','manufacturer':'not supplied in reference subset','kernel':'LoDoPaB reference preprocessing'})
    base=json.loads((MANIFESTS/'data_manifest_mayo_tcia.json').read_text())
    manifest={**base,'rows':rows,'counts':{dataset:len(rows)},
              'independent_patient_count':len({r['patient'] for r in rows}),
              'normalization':'Publisher constants MU_WATER=20, MU_AIR=.02, MU_MAX=81.35858 convert normalized attenuation to HU; HU+1024, inherited >2500-to-zero threshold, divide2500.',
              'grid_mapping':'362x362 references bilinearly resized to 512x512 before unchanged fan-beam projection; no per-image fitting or min-max rescaling.',
              'subset_rule':f'First two HDF5 members, {split} indices 0..255 in publisher shuffled order, fixed before inference.',
              'scope':'Independent LIDC-IDRI-derived image source; resimulated under project fan-beam geometry. Not the standard LoDoPaB parallel-beam/noisy-observation benchmark.',
              'source_download_manifest':(download/'download_manifest.json').relative_to(ROOT).as_posix()}
    output_manifest=MANIFESTS/('data_manifest_lodopab.json' if split=='test' else 'data_manifest_lodopab_confirmation.json')
    if split=='validation':
        old=json.loads((MANIFESTS/'data_manifest_lodopab.json').read_text())
        assert not ({r['patient'] for r in old['rows']} & {r['patient'] for r in rows})
        manifest['confirmation_contract']='Patient-disjoint publisher validation partition reserved for prospective confirmation after development on original cohorts. No use for checkpoint, method, horizon or coefficient selection.'
        output_manifest.write_text(json.dumps(manifest,indent=2))
        print(json.dumps({'n':len(rows),'independent_patients':manifest['independent_patient_count'],'confirmation':True,'patient_overlap':0},indent=2))
        return
    output_manifest.write_text(json.dumps(manifest,indent=2))
    combined={**base,'rows':base['rows']+rows,'counts':{**base['counts'],'LoDoPaB-LIDC':256},
              'source_contracts':['data_manifest_mayo_tcia.json','data_manifest_lodopab.json'],
              'cohort_relationship':'AAPM2016 and additional TCIA patients belong to related Mayo data resources. LIDC-derived LoDoPaB is the independent second image source.'}
    (MANIFESTS/'data_manifest_all.json').write_text(json.dumps(combined,indent=2))
    print(json.dumps({'n':len(rows),'independent_patients':manifest['independent_patient_count'],'range_examples':[float(np.load(input_path(rows[0]['path'])).min()),float(np.load(input_path(rows[0]['path'])).max())]},indent=2))


if __name__=='__main__':main()
