"""Reference loading in the original simulation intensity units."""
from pathlib import Path
import numpy as np
import pydicom
import torch
from .paths import input_path

def image(path):
    path = input_path(path)
    if Path(path).suffix=='.npy':
        values=np.load(path,allow_pickle=False).astype(np.float32)
        return torch.from_numpy(values).unsqueeze(0)
    d=pydicom.dcmread(path)
    # Express all scans in the same stored-value units as the original AAPM
    # inputs (slope=1, intercept=-1024), then preserve its exact preprocessing.
    raw=d.pixel_array.astype(np.float32)
    padding=d.get('PixelPaddingValue',None)
    values=raw*float(d.get('RescaleSlope',1))+float(d.get('RescaleIntercept',-1024))+1024.
    if padding is not None:
        values[raw==float(padding)]=0.
    values[values>2500]=0
    return torch.from_numpy(values/2500.).unsqueeze(0)
