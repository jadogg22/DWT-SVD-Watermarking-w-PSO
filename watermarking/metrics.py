# watermarking/metrics.py
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

# This script provides functions to calculate various performance metrics
# for the image watermarking algorithm. These metrics are crucial for evaluating
# the two main objectives: imperceptibility and robustness.

def calculate_metrics(original_wm, extracted_wm, original_host, watermarked_host, max_intensity_value=255.0):
    """
    Calculates a suite of metrics to evaluate the watermarking performance.

    This includes metrics for robustness (NCC, HD) and imperceptibility (PSNR, SSIM).

    Args:
        original_wm (np.ndarray): The original, ground-truth watermark image (float64, range [0, 1]).
        extracted_wm (np.ndarray): The extracted watermark, which may be noisy (float64).
        original_host (np.ndarray): The original, unwatermarked host image (float64, range [0, 255]).
        watermarked_host (np.ndarray): The watermarked host image (float64, range [0, 255]).
        max_intensity_value (float): The maximum possible pixel intensity value for the host image (e.g., 255.0).

    Returns:
        tuple: A tuple containing the calculated metrics:
            - psnr_val (float): Peak Signal-to-Noise Ratio.
            - ncc_val (float): Normalized Cross-Correlation.
            - hd_val (float): Hamming Distance.
            - ssim_val (float): Structural Similarity Index.
    """
    # --- Robustness Metrics (Watermark Comparison) ---
    
    # Binarize the extracted watermark for accurate comparison.
    # The raw extracted watermark is a float array with noise. Thresholding converts
    # it back to a binary (0 or 1) representation. Using the mean as a threshold
    # provides a simple but effective adaptive threshold.
    threshold = np.mean(extracted_wm)
    extracted_wm_binary = (extracted_wm > threshold).astype(np.uint8)
    
    # Ensure the original watermark is also in a binary uint8 format for consistent comparison.
    original_wm_binary = (original_wm > 0.5).astype(np.uint8)

    # --- Normalized Cross-Correlation (NCC) ---
    # NCC measures the similarity between the original and extracted watermarks.
    # A value of 1 indicates perfect similarity.
    # Handle the edge case where one of the images is flat (std dev is zero).
    orig_std = np.std(original_wm_binary)
    ext_std = np.std(extracted_wm_binary)
    
    if orig_std == 0 or ext_std == 0:
        ncc_val = 1.0 if np.array_equal(original_wm_binary, extracted_wm_binary) else 0.0
    else:
        ncc_val = np.mean((original_wm_binary - original_wm_binary.mean()) * (extracted_wm_binary - extracted_wm_binary.mean())) / (orig_std * ext_std)
    
    # --- Hamming Distance (HD) ---
    # HD measures the bit error rate. It's the fraction of pixels that are different
    # between the original and extracted binary watermarks. A value of 0 is a perfect extraction.
    hd_val = np.sum(original_wm_binary != extracted_wm_binary) / original_wm_binary.size
    
    # --- Imperceptibility Metrics (Host Image Comparison) ---

    # --- Peak Signal-to-Noise Ratio (PSNR) ---
    # PSNR measures the distortion between the original host and the watermarked host.
    # Higher PSNR values (e.g., > 35 dB) indicate that the watermark is less perceptible.
    psnr_val = psnr(original_host, watermarked_host, data_range=max_intensity_value)
    
    # --- Structural Similarity Index (SSIM) ---
    # SSIM measures the perceptual similarity between the two host images.
    # We normalize the images to [0, 1] for a consistent data range.
    original_host_norm = original_host / max_intensity_value
    watermarked_host_norm = watermarked_host / max_intensity_value
    ssim_val = ssim(original_host_norm, watermarked_host_norm, data_range=1.0)
    
    return psnr_val, ncc_val, hd_val, ssim_val
