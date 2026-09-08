"""Short bridge proposal with the frozen training schedule and FBP endpoint."""
import math
import torch
from .sampler import fbp_correction
from .solvers import cgme

@torch.no_grad()
def refine(model, condition, initial, fbp, y, native, op, config, seed,
           start_steps=8, correction='fbp', cg_steps=8, final_steps=32):
    eta = config.etas()
    et = torch.tensor(eta, device=fbp.device, dtype=fbp.dtype)
    gen = torch.Generator(device=fbp.device).manual_seed(seed)
    def randn():
        return torch.randn(fbp.shape, dtype=fbp.dtype, device=fbp.device, generator=gen)
    gamma = float(eta[start_steps-1])
    x = (1-gamma)*initial + gamma*fbp + config.xi*math.sqrt(gamma)*randn()
    for i in reversed(range(start_steps)):
        g=float(eta[i]); prev=float(eta[i-1]) if i else 0.
        a=prev/g; beta=(g-prev)/g
        variance=config.xi**2*prev/g*(g-prev)
        sigma=torch.exp(.5*torch.tensor(math.log(variance),device=x.device,dtype=x.dtype)) if i else 0.
        pred=model(x/torch.sqrt(et[i]*config.xi**2+1),condition,torch.tensor([i],device=x.device)).clamp(-1,1)
        z=randn()
        if i:
            if correction=='fbp':pred=fbp_correction(pred,y,native)[0]
            elif correction=='cgme':pred=cgme(pred,y,op,cg_steps)
            elif correction!='none':raise ValueError(correction)
        x=a*x+beta*pred+sigma*z
    return cgme(x,y,op,final_steps) if final_steps else x
