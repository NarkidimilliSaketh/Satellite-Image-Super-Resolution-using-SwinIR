import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim_metric

def calculate_psnr(img1: np.ndarray, img2: np.ndarray, crop_border: int = 0) -> float:
    """
    Calculate PSNR (Peak Signal-to-Noise Ratio).
    Args:
        img1 (ndarray): Image 1 (H, W, C) or (H, W), dtype uint8.
        img2 (ndarray): Image 2 (H, W, C) or (H, W), dtype uint8.
        crop_border (int): Cropped pixels in each edge of an image.
    Returns:
        float: PSNR value.
    """
    assert img1.shape == img2.shape, f"Image shapes are different: {img1.shape}, {img2.shape}."
    
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    
    if mse == 0:
        return float('inf')
        
    return 20. * np.log10(255. / np.sqrt(mse))

def calculate_rmse(img1: np.ndarray, img2: np.ndarray, crop_border: int = 0) -> float:
    """Calculate RMSE (Root Mean Squared Error)."""
    assert img1.shape == img2.shape, f"Image shapes are different: {img1.shape}, {img2.shape}."
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]
    
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    return float(np.sqrt(mse))

def calculate_mse(img1: np.ndarray, img2: np.ndarray, crop_border: int = 0) -> float:
    """Calculate MSE (Mean Squared Error)."""
    assert img1.shape == img2.shape, f"Image shapes are different: {img1.shape}, {img2.shape}."
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]
    
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    return float(np.mean((img1 - img2) ** 2))



def calculate_ssim(img1: np.ndarray, img2: np.ndarray, crop_border: int = 0) -> float:
    """
    Calculate SSIM (Structural Similarity).
    Args:
        img1 (ndarray): Image 1 (H, W, C), dtype uint8.
        img2 (ndarray): Image 2 (H, W, C), dtype uint8.
        crop_border (int): Cropped pixels in each edge of an image.
    Returns:
        float: SSIM value.
    """
    assert img1.shape == img2.shape, f"Image shapes are different: {img1.shape}, {img2.shape}."
    
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if img1.ndim == 2:
        return ssim_metric(img1, img2, data_range=255)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            # Note: SSIM is often calculated on the Y channel (luminance) in SR
            img1_y = cv2.cvtColor(img1, cv2.COLOR_RGB2YCrCb)[:, :, 0]
            img2_y = cv2.cvtColor(img2, cv2.COLOR_RGB2YCrCb)[:, :, 0]
            return ssim_metric(img1_y, img2_y, data_range=255)
        else:
            return ssim_metric(img1, img2, channel_axis=2, data_range=255)
    else:
        raise ValueError(f"Wrong input image dimensions: {img1.ndim}.")
