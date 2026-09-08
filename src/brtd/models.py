"""Load the unchanged residual prior and high-frequency condition weights."""
import torch
from model import Unet, FBPConvNet
from .paths import CHECKPOINTS
from .metrics import sha256

def load_models(device):
    model_path = CHECKPOINTS / "residual_prior.pt"
    high_path = CHECKPOINTS / "high_frequency.pth"
    model = Unet(dim=64, input_channels=1, hf_channels=1, dim_mults=(1, 2, 4, 8), flash_attn=False).to(device).eval()
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["ema"])
    step = checkpoint["step"]
    del checkpoint
    high = FBPConvNet().to(device).eval()
    high.load_state_dict(torch.load(high_path, map_location="cpu", weights_only=True))
    return model, high, {"model": str(model_path), "model_sha256": sha256(model_path),
                         "high": str(high_path), "high_sha256": sha256(high_path), "training_step": step}
