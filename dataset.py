import os
import cv2
import glob
import torch
from torch.utils.data import Dataset
import numpy as np
import random
from utils import generate_lr_bicubic

class SatelliteDataset(Dataset):
    def __init__(self, hr_dir, lr_dir, scale=4, patch_size=48, mode="train"):
        """
        Args:
            hr_dir (str): Directory with high-resolution images.
            lr_dir (str): Directory where low-resolution images are/will be stored.
            scale (int): Downsampling scale factor.
            patch_size (int): Size of the LR patch to crop during training.
            mode (str): 'train', 'val', or 'test'.
        """
        self.hr_dir = hr_dir
        self.lr_dir = lr_dir
        self.scale = scale
        self.patch_size = patch_size
        self.mode = mode
        
        self.hr_paths = []
        for ext in ['png', 'jpg', 'jpeg', 'PNG', 'JPG', 'JPEG']:
            self.hr_paths.extend(glob.glob(os.path.join(hr_dir, '**', f'*.{ext}'), recursive=True))
        self.hr_paths = sorted(self.hr_paths)
        
        if len(self.hr_paths) == 0:
            print(f"Warning: No images found in {hr_dir}")
            
    def __len__(self):
        return len(self.hr_paths)

    def _augment(self, hr_patch, lr_patch):
        # Random horizontal flip
        if random.random() > 0.5:
            hr_patch = cv2.flip(hr_patch, 1)
            lr_patch = cv2.flip(lr_patch, 1)
            
        # Random vertical flip
        if random.random() > 0.5:
            hr_patch = cv2.flip(hr_patch, 0)
            lr_patch = cv2.flip(lr_patch, 0)
            
        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            hr_patch = np.rot90(hr_patch, k)
            lr_patch = np.rot90(lr_patch, k)
            
        return hr_patch.copy(), lr_patch.copy()

    def __getitem__(self, idx):
        hr_path = self.hr_paths[idx]
        rel_path = os.path.relpath(hr_path, self.hr_dir)
        lr_path = os.path.join(self.lr_dir, rel_path)
        
        # Ensure LR directory exists for this specific image
        os.makedirs(os.path.dirname(lr_path), exist_ok=True)
        
        # Ensure LR exists
        if not os.path.exists(lr_path):
            hr_img, lr_img = generate_lr_bicubic(hr_path, lr_path, scale=self.scale)
        else:
            hr_img = cv2.imread(hr_path)
            lr_img = cv2.imread(lr_path)
            
        # OpenCV reads in BGR, convert to RGB
        hr_img = cv2.cvtColor(hr_img, cv2.COLOR_BGR2RGB)
        lr_img = cv2.cvtColor(lr_img, cv2.COLOR_BGR2RGB)

        if self.mode == "train":
            # Random Crop
            h, w = lr_img.shape[:2]
            lr_patch_size = self.patch_size
            hr_patch_size = self.patch_size * self.scale
            
            if h <= lr_patch_size or w <= lr_patch_size:
                # If image is too small, just resize it (fallback)
                lr_patch = cv2.resize(lr_img, (lr_patch_size, lr_patch_size))
                hr_patch = cv2.resize(hr_img, (hr_patch_size, hr_patch_size))
            else:
                x = random.randint(0, w - lr_patch_size)
                y = random.randint(0, h - lr_patch_size)
                
                lr_patch = lr_img[y:y+lr_patch_size, x:x+lr_patch_size, :]
                
                hx, hy = x * self.scale, y * self.scale
                hr_patch = hr_img[hy:hy+hr_patch_size, hx:hx+hr_patch_size, :]
                
            hr_patch, lr_patch = self._augment(hr_patch, lr_patch)
        else:
            # During val/test, we typically take the whole image.
            # Just ensure dims are divisible by scale
            h, w = lr_img.shape[:2]
            h = h - h % self.scale
            w = w - w % self.scale
            
            lr_patch = lr_img[:h, :w, :]
            hr_patch = hr_img[:h*self.scale, :w*self.scale, :]

        # Normalize and to Tensor (H,W,C) -> (C,H,W)
        lr_tensor = torch.from_numpy(lr_patch.transpose(2, 0, 1)).float() / 255.0
        hr_tensor = torch.from_numpy(hr_patch.transpose(2, 0, 1)).float() / 255.0

        return lr_tensor, hr_tensor
