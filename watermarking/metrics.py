import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from scipy.ndimage import median_filter 

def calculate_metrics(original_wm: np.ndarray, extracted_wm: np.ndarray, original_host: np.ndarray, watermarked_host: np.ndarray, max_intensity_value: float = 255.0):
    
    # --- 1. CLEANUP STEP (The Magic Eraser) ---
    # Apply a median filter to the raw float data to remove salt-and-pepper noise
    # size=3 means a 3x3 window. This kills single-pixel dots.
    cleaned_wm = median_filter(extracted_wm, size=3)
    
    # --- 2. Binarization ---
    # Now threshold the CLEANED image
    threshold = np.mean(cleaned_wm)
    extracted_binary = (cleaned_wm > threshold).astype(np.uint8)
    original_binary = (original_wm > 0.5).astype(np.uint8)

    # --- 3. Robustness (NCC & HD) ---
    # HD (Hamming Distance)
    hd_val = np.sum(original_binary != extracted_binary) / original_binary.size
    
    # NCC (Normalized Cross-Correlation)
    orig_std = np.std(original_binary)
    ext_std = np.std(extracted_binary)
    
    if orig_std == 0 or ext_std == 0:
        ncc_val = 1.0 if np.array_equal(original_binary, extracted_binary) else 0.0
    else:
        ncc_val = np.mean((original_binary - np.mean(original_binary)) * (extracted_binary - np.mean(extracted_binary))) / (orig_std * ext_std)
    
    # --- 4. Imperceptibility (PSNR) ---
    psnr_val = psnr(original_host, watermarked_host, data_range=max_intensity_value)
    
    return psnr_val, ncc_val, hd_val