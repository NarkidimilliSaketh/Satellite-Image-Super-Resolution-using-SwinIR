import os
import torch
import numpy as np
import cv2
import urllib.request
from typing import Optional

def download_weights(url: str, save_path: str):
    """Download pre-trained weights if they don't exist."""
    if not os.path.exists(save_path):
        print(f"Downloading pre-trained weights from {url}...")
        urllib.request.urlretrieve(url, save_path)
        print("Download complete.")
    else:
        print("Pre-trained weights already exist.")

def tensor2img(tensor: torch.Tensor, rgb2bgr: bool = True, min_max: tuple = (0, 1)) -> np.ndarray:
    """
    Convert a PyTorch tensor to a numpy image.
    Args:
        tensor (Tensor): Image tensor, shape (C, H, W) or (B, C, H, W).
        rgb2bgr (bool): Whether to convert RGB to BGR for OpenCV.
        min_max (tuple): Min and max values for normalization.
    Returns:
        np.ndarray: Image array in uint8 format.
    """
    if tensor.dim() == 4:
        # Take the first image in the batch
        tensor = tensor[0]
    
    tensor = tensor.detach().cpu().float()
    tensor = tensor.clamp_(*min_max)
    tensor = (tensor - min_max[0]) / (min_max[1] - min_max[0])  # Normalize to [0, 1]
    
    img_np = tensor.numpy()
    img_np = np.transpose(img_np, (1, 2, 0)) # (C, H, W) -> (H, W, C)
    
    if rgb2bgr and img_np.shape[2] == 3:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
    img_np = (img_np * 255.0).round().astype(np.uint8)
    return img_np

def save_img(img: np.ndarray, img_path: str):
    """Save numpy image to disk."""
    cv2.imwrite(img_path, img)

def generate_lr_bicubic(hr_img_path: str, lr_img_path: str, scale: int = 4):
    """
    Generate LR image from HR image using Bicubic downsampling.
    """
    hr_img = cv2.imread(hr_img_path)
    if hr_img is None:
        raise ValueError(f"Could not read image: {hr_img_path}")
        
    h, w = hr_img.shape[:2]
    
    # Ensure dimensions are divisible by scale
    h = h - h % scale
    w = w - w % scale
    hr_img = hr_img[:h, :w, :]
    
    # Generate LR via Bicubic interpolation
    lr_img = cv2.resize(hr_img, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)
    
    cv2.imwrite(lr_img_path, lr_img)
    return hr_img, lr_img
