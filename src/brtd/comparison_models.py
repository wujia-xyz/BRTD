"""Inference adapters for independent CT networks already supplied in the project.

The LEARN adapter retains the exact blocks and checkpoint names in
对比/unrolling.py, replacing only its ground-truth argument by measured y.
It is labeled LEARN-FBP, not silently described as the full LEARN++ method.
"""
from pathlib import Path
import importlib.util

import torch
from torch import nn

from model import FBPConvNet

from .paths import RESOURCE_ROOT as ROOT, ROOT as PROJECT_ROOT, CHECKPOINTS


class ResidualFBPConvNet(FBPConvNet):
    def forward(self,x):
        # The full-image baseline in 对比/fbpconvnet.py adds its input back.
        # The auxiliary high-frequency class in root model.py does not.
        return super().forward(x)+x


class Fidelity(nn.Module):
    def __init__(self,radon):
        super().__init__();self.weight=nn.Parameter(torch.zeros(()));self.radon=radon
    def forward(self,x,y):
        residual=self.radon.forward(x)-y
        return x-self.weight*self.radon.backward(self.radon.filter_sinogram(residual))


class IterBlock(nn.Module):
    def __init__(self,radon):
        super().__init__();self.block1=Fidelity(radon)
        self.block2=nn.Sequential(nn.Conv2d(1,48,5,padding=2),nn.ReLU(),nn.Conv2d(48,48,5,padding=2),nn.ReLU(),nn.Conv2d(48,1,5,padding=2))
        self.relu=nn.ReLU()
    def forward(self,x,y):return self.relu(self.block1(x,y)+self.block2(x))


class LEARNFBP(nn.Module):
    def __init__(self,radon):
        super().__init__();self.model=nn.ModuleList([IterBlock(radon) for _ in range(50)])
    def forward(self,x,y):
        for block in self.model:x=block(x,y)
        return x


def load(name,radon,device='cuda'):
    if name=='FBPConvNet':net=ResidualFBPConvNet();path=ROOT/'对比/权重/fbpconv_64.pth'
    elif name=='NAFNet':
        architecture=PROJECT_ROOT/'resources/architectures/NAFNet_arch.py'
        if not architecture.is_file():architecture=ROOT/'对比/NAFNet_arch.py'
        spec=importlib.util.spec_from_file_location('benchmark_nafnet',architecture)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        # Read architecture dimensions from the checkpoint, not the stale
        # training script's width=64 setting. This checkpoint has width=32.
        net=module.NAFNet(img_channel=1,width=32,middle_blk_num=1,enc_blk_nums=[1,1,1,28],dec_blk_nums=[1,1,1,1])
        path=ROOT/'对比/权重/nafnet_64.pth'
    elif name=='LEARN-FBP':net=LEARNFBP(radon);path=ROOT/'对比/权重/learn_64.pth'
    else:raise ValueError(name)
    published_path=CHECKPOINTS/path.name
    if published_path.is_file():path=published_path
    state=torch.load(path,map_location='cpu',weights_only=True)
    net.load_state_dict(state,strict=True)
    return net.to(device).eval(),path
