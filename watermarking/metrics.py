# watermarking/metrics.py
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

def calculate_metrics(original_wm, extracted_wm, original_host, watermarked_host, max_intensity_value=255.0):
    """
    Calculates PSNR, NCC, and HD metrics.
    """
    # Binarize the extracted watermark for NCC and HD
    # A threshold of 0.5 is common for normalized watermarks, but mean can be robust
    threshold = np.mean(extracted_wm)
    extracted_wm_binary = (extracted_wm > threshold).astype(np.uint8)
    
    # Ensure original watermark is also binary for comparison
    original_wm_binary = (original_wm > np.mean(original_wm)).astype(np.uint8)

    # --- Normalized Cross-Correlation (NCC) ---
    # Handle potential std dev of zero if the image is flat
    orig_std = np.std(original_wm_binary)
    ext_std = np.std(extracted_wm_binary)
    
    if orig_std == 0 or ext_std == 0:
        ncc_val = 1.0 if np.array_equal(original_wm_binary, extracted_wm_binary) else 0.0
    else:
        ncc_val = np.mean((original_wm_binary - original_wm_binary.mean()) * (extracted_wm_binary - extracted_wm_binary.mean())) / (orig_std * ext_std)
    
    # --- Hamming Distance (HD) ---
    hd_val = np.sum(original_wm_binary != extracted_wm_binary) / original_wm_binary.size
    
    # --- Peak Signal-to-Noise Ratio (PSNR) ---
    psnr_val = psnr(original_host, watermarked_host, data_range=max_intensity_value)
    
    return psnr_val, ncc_val, hd_val
