"""Bounded Residual Transport Diffusion for 64-view CT reconstruction."""
from . import paths

__all__ = ['BRTD', 'BRTDConfig']

def __getattr__(name):
    if name in __all__:
        from .reconstruction import BRTD, BRTDConfig
        return {'BRTD': BRTD, 'BRTDConfig': BRTDConfig}[name]
    raise AttributeError(name)
