"""Independent finite-dimensional checks of the bounded-transport claims."""
from ..paths import CHECKS
from pathlib import Path
import json

import numpy as np
import torch

from ..transport import shrink


def main():
    rng=np.random.default_rng(18927)
    a=rng.normal(size=(9,23))
    q=np.linalg.pinv(a)@a;p=np.eye(23)-q
    x0=rng.normal(size=23);y=a@x0
    initial=rng.normal(size=23)
    anchor=np.linalg.pinv(a)@y+p@initial
    radius=1.7
    def psi(v,power):
        t=torch.tensor(v,dtype=torch.float64)
        # Production API defines the radius per component.
        return shrink(t,radius/np.sqrt(v.size),power)[0].numpy()
    result={'seed':18927,'dimension':23,'measurement_dimension':9,'radius_l2':radius,'powers':{}}
    for power in [1.,1.5,2.]:
        max_ratio=0.;max_norm=0.;max_fidelity=0.;max_jac=0.
        for i in range(5000):
            v=p@rng.normal(size=23);v*=radius*10**rng.uniform(-2,2)/np.linalg.norm(v)
            w=p@rng.normal(size=23);w*=radius*10**rng.uniform(-2,2)/np.linalg.norm(w)
            sv,sw=psi(v,power),psi(w,power)
            max_ratio=max(max_ratio,np.linalg.norm(sv-sw)/np.linalg.norm(v-w))
            max_norm=max(max_norm,np.linalg.norm(sv))
            max_fidelity=max(max_fidelity,np.linalg.norm(a@(anchor+sv)-y))
            if i<100:
                # Central differences exercise the implementation, not its analytic Jacobian.
                eps=1e-6
                jac=np.column_stack([(psi(v+eps*np.eye(23)[j],power)-psi(v-eps*np.eye(23)[j],power))/(2*eps) for j in range(23)])
                max_jac=max(max_jac,np.linalg.svd(jac,compute_uv=False)[0])
        assert max_ratio<=1+1e-10
        assert max_norm<=radius+1e-10
        assert max_fidelity<1e-10
        assert max_jac<1+1e-6
        result['powers'][str(power)]={'maximum_pairwise_ratio':max_ratio,'maximum_update_norm':max_norm,
             'maximum_measurement_defect':max_fidelity,'maximum_numerical_jacobian_norm':max_jac}
    # Sharp exclusions: p<1 has unbounded radius; p>2 violates nonexpansiveness.
    small_power_norm=radius*(1e6**.5)
    t1,t2=radius*(1+1e-6),radius*(1+2e-6)
    p3_ratio=abs(radius**3/t1**2-radius**3/t2**2)/(t2-t1)
    assert small_power_norm>1000*radius-1e-8 and p3_ratio>1.99
    result['excluded_power_half_at_million_radius']=small_power_norm
    result['excluded_power_three_local_ratio']=p3_ratio
    s=np.diag(rng.uniform(0,1,size=23));closed=q@s@q+p@s@p
    delta=p@rng.normal(size=23)
    result['raw_spatial_filter_ray_leak']=float(np.linalg.norm(a@s@delta))
    result['closed_spatial_filter_ray_leak']=float(np.linalg.norm(a@closed@delta))
    assert result['raw_spatial_filter_ray_leak']>.01
    assert result['closed_spatial_filter_ray_leak']<1e-10
    # Measurable clean-error identity and failure for a null-space update.
    h=rng.normal(size=23);w=rng.normal(size=9);d=a.T@w
    visible_formula=2*w@(a@h-y)-d@d
    actual=np.linalg.norm(h-x0)**2-np.linalg.norm(h-d-x0)**2
    result['identifiable_gain_error']=float(abs(visible_formula-actual))
    assert abs(visible_formula-actual)<1e-10
    z=p@rng.normal(size=23)
    endpoint2=x0+z
    diff1=np.linalg.norm(h-x0)**2-np.linalg.norm(h-z-x0)**2
    diff2=np.linalg.norm(h-endpoint2)**2-np.linalg.norm(h-z-endpoint2)**2
    result['same_measurement_null_gain_change']=float(diff1-diff2)
    assert abs(diff1-diff2)>1e-3
    out=CHECKS/'reorganized_theory_checks.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
