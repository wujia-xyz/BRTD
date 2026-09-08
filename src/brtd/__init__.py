"""Bounded Residual Transport Diffusion for the frozen 64-view CT protocol."""
from . import paths

__all__ = ['BRTD', 'BRTDConfig']

def __getattr__(name):
    if name in __all__:
        from .reconstruction import BRTD, BRTDConfig
        return {'BRTD': BRTD, 'BRTDConfig': BRTDConfig}[name]
    raise AttributeError(name)
