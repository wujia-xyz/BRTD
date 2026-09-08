"""A bounded, nonexpansive map for a diffusion-generated null residual.

For psi_p(d)=d*min(1,(R/||d||)^p), boundedness and nonexpansiveness
hold simultaneously for 1 <= p <= 2. The upper endpoint p=2 gives the
fastest power-law rejection of large residuals within this family.
"""
import torch


def shrink(d, radius_rms, power=2.):
    if radius_rms<=0 or not 1<=power<=2:
        raise ValueError('Require positive radius and power in [1,2].')
    rms=d.double().square().mean().sqrt()
    gain=(float(radius_rms)/rms.clamp_min(1e-30)).pow(power).clamp(max=1.)
    return d*gain.to(d.dtype), float(gain), float(rms)
