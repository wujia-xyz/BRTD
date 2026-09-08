"""Final, complete-cohort BRTD aggregation with patient-level uncertainty."""
from ..paths import MANIFESTS, CONFIGS, RUNS as STUDY, AGGREGATE
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np




DATASETS=['AAPM2016','TCIA-LDCT2020','LoDoPaB-LIDC','LoDoPaB-LIDC-confirm']
BASE=['FBP','FBPConvNet','NAFNet','ResShift','LEARN-FBP','MCRD']
EXTRA=['LEARN+CGME128','LEARN+CGME256','BRTD','BRTD-p1','BRTD-half','BRTD-unbounded','BRTD-one-step']
METRICS=['psnr','ssim','mse','relative_projection_residual']


def read_run(name):
    directory=STUDY/name
    if not (directory/'summary.json').exists():raise RuntimeError(f'Incomplete run: {name}')
    with open(directory/'metrics.csv',newline='') as stream:rows=list(csv.DictReader(stream))
    for row in rows:
        for key in METRICS+['seconds']:row[key]=float(row[key])
        if 'correction_rms' in row:row['correction_rms']=float(row['correction_rms'])
        for key in ['gain_p2','proposal_null_rms']:
            if key in row:row[key]=float(row[key])
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(AGGREGATE));args=parser.parse_args()
    inputs=json.loads((MANIFESTS/'data_manifest_all.json').read_text())['rows']
    confirmation=json.loads((MANIFESTS/'data_manifest_lodopab_confirmation.json').read_text())['rows']
    assert not ({r['patient'] for r in inputs} & {r['patient'] for r in confirmation})
    inputs+=confirmation
    input_map={r['path']:r for r in inputs};assert len(input_map)==1193
    sources=['main_networks_v2','lodopab_networks','resshift_k2_all',
             'confirmation_networks_v1','confirmation_resshift_v1',
             'brtd_aapm_v2','brtd_tcia_v2','brtd_lodopab_v2','brtd_confirmation_v2']
    records={};duplicate_deviation=0.;source_info=[]
    for name in sources:
        rows=read_run(name)
        source_info.append({'run':name,'n_rows':len(rows),
            'metrics_sha256':hashlib.sha256((STUDY/name/'metrics.csv').read_bytes()).hexdigest()})
        for row in rows:
            key=(row['path'],row['method'])
            assert row['dataset']==input_map[row['path']]['dataset']
            assert row['patient']==input_map[row['path']]['patient']
            assert all(np.isfinite(row[k]) for k in METRICS)
            if key in records:
                assert row['method']=='LEARN-FBP'
                difference=max(abs(row[k]-records[key][k]) for k in METRICS)
                duplicate_deviation=max(difference,duplicate_deviation)
                assert difference<1e-3,(name,key,difference)
            else:records[key]={**row,'source_run':name}
    expected={(path,method) for path in input_map for method in BASE+EXTRA}
    assert set(records)==expected and len(records)==15509
    radius=json.loads((CONFIGS/'BRTD_PROTOCOL.json').read_text())['radius_rms']
    brtd=[r for r in records.values() if r['method']=='BRTD']
    max_radius=max(r['correction_rms'] for r in brtd)
    assert max_radius<=radius+1e-6,(max_radius,radius)
    summaries={};patients=[];pairs=[]
    for dataset in DATASETS:
        cohort=[r for r in records.values() if r['dataset']==dataset]
        summaries[dataset]={}
        for method in BASE+EXTRA:
            group=[r for r in cohort if r['method']==method]
            summary={'n_images':len(group),'n_patients':len(set(r['patient'] for r in group)),
                     **{k:float(np.mean([r[k] for r in group])) for k in METRICS+['seconds']}}
            if method=='BRTD':
                summary['gain_median']=float(np.median([r['gain_p2'] for r in group]))
                summary['attenuated_fraction']=float(np.mean([r['gain_p2']<1 for r in group]))
            summaries[dataset][method]=summary
            for patient in sorted(set(r['patient'] for r in group)):
                pg=[r for r in group if r['patient']==patient]
                patients.append({'dataset':dataset,'method':method,'patient':patient,'n_images':len(pg),
                                 **{k:float(np.mean([r[k] for r in pg])) for k in METRICS}})
        ref={r['path']:r for r in cohort if r['method']=='BRTD'}
        for comparator in [m for m in BASE+EXTRA if m!='BRTD']:
            group=[r for r in cohort if r['method']==comparator]
            pg=defaultdict(list)
            for row in group:
                pg[row['patient']].append([ref[row['path']][k]-row[k] for k in METRICS])
            values=np.array([v for g in pg.values() for v in g])
            means=np.array([np.mean(pg[p],axis=0) for p in sorted(pg)])
            totals=np.array([np.sum(pg[p],axis=0) for p in sorted(pg)])
            counts=np.array([len(pg[p]) for p in sorted(pg)])
            pair={'dataset':dataset,'comparator':comparator,'n_images':len(group),'n_patients':len(pg),
                  'image_mean_delta':dict(zip(METRICS,values.mean(axis=0).tolist())),
                  'patient_mean_delta':dict(zip(METRICS,means.mean(axis=0).tolist())),
                  'image_wins':dict(zip(METRICS,(values>0).sum(axis=0).tolist())),
                  'patient_deltas':{p:dict(zip(METRICS,means[i].tolist())) for i,p in enumerate(sorted(pg))},
                  'relative_mse_reduction':1-summaries[dataset]['BRTD']['mse']/summaries[dataset][comparator]['mse']}
            if len(pg)>2:
                rng=np.random.default_rng(91802)
                sample=rng.integers(0,len(pg),size=(10000,len(pg)))
                macro=means[sample].mean(axis=1)
                micro=totals[sample].sum(axis=1)/counts[sample].sum(axis=1)[:,None]
                pair['patient_bootstrap_95ci']={k:np.quantile(macro[:,i],[.025,.975]).tolist() for i,k in enumerate(METRICS)}
                pair['cluster_bootstrap_image_mean_95ci']={k:np.quantile(micro[:,i],[.025,.975]).tolist() for i,k in enumerate(METRICS)}
            pairs.append(pair)
    output={'method':'BRTD','numerical_version':'v2','n_unique_images':len(input_map),'n_unique_image_method_records':len(records),
        'source_groups':['Mayo/AAPM','LIDC'],'sources':source_info,'summary':summaries,'paired':pairs,
        'duplicate_initializer_max_metric_difference':duplicate_deviation,
        'maximum_BRTD_update_rms':max_radius,'calibrated_radius_rms':radius,
        'confirmation_patient_overlap':0,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(output,indent=2))
    fields=['dataset','patient','path','method',*METRICS,'seconds','source_run','gain_p2','proposal_null_rms','correction_rms']
    with open(out/'all_metrics.csv','w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(records.values())
    with open(out/'patient_metrics.csv','w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(patients[0]));writer.writeheader();writer.writerows(patients)
    concise={'n_images':len(input_map),'n_image_method_records':len(records),
             'initializer_reproduction_max_difference':duplicate_deviation,'radius_check':max_radius,
             'confirmation_vs_CG256':next(r for r in pairs if r['dataset']=='LoDoPaB-LIDC-confirm' and r['comparator']=='LEARN+CGME256')}
    print(json.dumps(concise,indent=2))


if __name__=='__main__':main()
