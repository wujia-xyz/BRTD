"""Native-map, transpose and public-interface checks for the final numerical backend."""
from ..paths import MANIFESTS, RUNS as STUDY, CHECKS
from pathlib import Path
import json

import numpy as np
import torch

from ..data import image
from ..reconstruction import BRTD


@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.manual_seed(14277)
    solver=BRTD();op=solver.operator;native=solver.native
    random=[]
    for i in range(5):
        x=torch.randn(1,1,512,512,device='cuda');y=torch.randn(1,1,64,736,device='cuda',dtype=torch.float64)
        ax=op.forward(x);nx=native.forward(x);aty=op.transpose(y)
        defect=abs(float((ax*y).sum()-(x.double()*aty).sum()))/float(x.norm()*y.norm())
        random.append({'relative_native_disagreement':float((ax-nx).norm()/nx.norm()),'normalized_transpose_defect':defect})
    paths=json.loads((MANIFESTS/'development.json').read_text())['paths']
    training=[]
    for path in paths:
        x=image(path)[None].cuda();ax=op.forward(x);nx=native.forward(x)
        training.append({'path':path,'relative_native_disagreement':float((ax-nx).norm()/nx.norm())})
    cases=[]
    for run,index in [('brtd_aapm_v2',112),('brtd_tcia_v2',49),('brtd_confirmation_v2',0)]:
        row=json.loads((STUDY/run/'manifest.json').read_text())['inputs'][index]
        x=image(row['path'])[None].cuda();y=native.forward(x)
        one=solver(y,row['seed']);two=solver(y,row['seed'])
        saved=torch.tensor(np.load(STUDY/run/f'example_{index:04d}.npz')['BRTD'],device='cuda')[None,None]
        repeat_error=float((one-two).abs().max());stored_error=float((one-saved).abs().max())
        assert repeat_error==0.,repeat_error
        assert stored_error<5e-6,stored_error
        cases.append({'run':run,'index':index,'maximum_repeat_difference':repeat_error,'maximum_saved_output_difference':stored_error})
    result={'backend':'fixed-order segmented sums, float64 linear solves','random_checks':random,
        'training_checks':training,'public_interface_checks':cases,
        'maximum_native_random_disagreement':max(r['relative_native_disagreement'] for r in random),
        'maximum_native_ct_disagreement':max(r['relative_native_disagreement'] for r in training),
        'maximum_transpose_defect':max(r['normalized_transpose_defect'] for r in random)}
    assert result['maximum_native_random_disagreement']<1e-5
    assert result['maximum_native_ct_disagreement']<1e-5
    assert result['maximum_transpose_defect']<1e-12
    (CHECKS/'reorganized_operator_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
