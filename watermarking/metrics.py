import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from scipy.ndimage import median_filter 

def calculate_metrics(original_wm: np.ndarray, extracted_wm: np.ndarray, original_host: np.ndarray, watermarked_host: np.ndarray, max_intensity_value: float = 255.0):
    
    # Apply a median filter to both the original and extracted watermarks to ensure consistent processing.
    cleaned_extracted_wm = median_filter(extracted_wm, size=3)
    cleaned_original_wm = median_filter(original_wm, size=3)
    
    # --- 2. Binarization ---
    # Now threshold the CLEANED images
    threshold_extracted = np.mean(cleaned_extracted_wm)
    extracted_binary = (cleaned_extracted_wm > threshold_extracted).astype(np.uint8)

    threshold_original = np.mean(cleaned_original_wm)
    original_binary = (cleaned_original_wm > threshold_original).astype(np.uint8)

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