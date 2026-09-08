"""Bounded Residual Transport Diffusion; input is a measured sinogram."""
from dataclasses import dataclass
import torch
from pytorch_wavelets import DWTForward, DWTInverse
from fdps_scheme_b.radon64 import create_radon64
from .comparison_models import load
from .models import load_models
from .sampler import SamplerConfig
from .bridge import refine
from .solvers import cgme
from .transport import shrink
from .operator import StableMatchedOperator

@dataclass(frozen=True)
class BRTDConfig:
    horizon: int = 4
    projection_steps: int = 128
    radius_rms: float = 0.0033294608126867016
    power: float = 2.

class BRTD:
    def __init__(self, device='cuda', config=BRTDConfig()):
        self.config = self.transport_config = config
        self.native = create_radon64(device)
        self.operator = StableMatchedOperator(device=device)
        self.model, self.high, self.weights = load_models(device)
        self.initializer, self.initializer_path = load('LEARN-FBP', self.native, device)
        self.dwt = DWTForward(J=1, mode='zero', wave='db1').to(device)
        self.idwt = DWTInverse(mode='zero', wave='db1').to(device)
        self.bridge_config = SamplerConfig()

    @torch.no_grad()
    def prepare(self,y):
        # The native library needs its volume shape before backprojection.
        self.native.volume.set_size(512,512)
        b=self.native.backward(self.native.filter_sinogram(y))
        u=self.initializer(b,y)
        low,detail=self.dwt(b)
        c=self.high(self.idwt((torch.zeros_like(low),detail)))
        return b,u,c

    @torch.no_grad()
    def proposal(self,y,b,u,c,seed,horizon=None):
        return refine(self.model,c,u,b,y,self.native,self.operator,self.bridge_config,
            seed,self.config.horizon if horizon is None else horizon,'fbp',final_steps=0)

    @torch.no_grad()
    def null_residual(self,u,h):
        zero=torch.zeros((1,1,64,736),device=u.device,dtype=u.dtype)
        return cgme(h-u,zero,self.operator,self.transport_config.projection_steps)

    @torch.no_grad()
    def finish(self,u,h,y):
        anchor=cgme(u,y,self.operator,self.transport_config.projection_steps)
        delta=self.null_residual(u,h)
        update,_,_=shrink(delta,self.transport_config.radius_rms,self.transport_config.power)
        return anchor+update

    @torch.no_grad()
    def __call__(self,y,seed=20260907):
        if y.shape!=(1,1,64,736) or not torch.isfinite(y).all():
            raise ValueError('Expected finite measurements of shape [1,1,64,736].')
        b,u,c=self.prepare(y)
        h=self.proposal(y,b,u,c,seed)
        return self.finish(u,h,y)
