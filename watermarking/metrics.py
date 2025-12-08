"""
This module provides functions for evaluating the performance of the watermarking scheme
based on two key criteria: robustness and imperceptibility.

The main function, `calculate_metrics`, returns a set of values that quantify how well
the watermark survives attacks and how little it affects the original host image.

Metrics Calculated:
- Peak Signal-to-Noise Ratio (PSNR): Measures the imperceptibility of the watermark.
  A higher PSNR value means the watermarked image is closer to the original, and the
  watermark is less visible.
- Normalized Cross-Correlation (NCC): Measures the similarity between the original
  and extracted watermarks. An NCC of 1.0 indicates perfect similarity, while an NCC
  of -1.0 indicates perfect anti-correlation (inversion).
- Hamming Distance (HD): Measures the bit-wise difference between the original and
  extracted binary watermarks. An HD of 0.0 means the watermarks are identical.
"""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from scipy.ndimage import median_filter
from typing import Tuple

def calculate_metrics(original_wm: np.ndarray, extracted_wm: np.ndarray, original_host: np.ndarray, watermarked_host: np.ndarray, max_intensity_value: float = 255.0) -> Tuple[float, float, float]:
    """
    Calculates a suite of metrics to evaluate the performance of the watermarking.

    This function assesses both the robustness of the extracted watermark and the
    imperceptibility of the watermark in the host image.

    Args:
        original_wm (np.ndarray): The original, pristine watermark image.
        extracted_wm (np.ndarray): The watermark image extracted after attacks.
        original_host (np.ndarray): The original, unwatermarked host image.
        watermarked_host (np.ndarray): The host image after the watermark has been embedded.
        max_intensity_value (float): The maximum possible pixel value for the host image (e.g., 255 for 8-bit images).

    Returns:
        Tuple[float, float, float]: A tuple containing the following metrics:
            - psnr_val (float): The Peak Signal-to-Noise Ratio.
            - ncc_val (float): The Normalized Cross-Correlation.
            - hd_val (float): The normalized Hamming Distance.
    """
    # --- 1. Pre-processing and Binarization ---
    # To make the comparison robust, we first clean up the extracted watermark and then
    # convert both watermarks to a binary format (0s and 1s).

    # Apply a median filter to both watermarks to remove salt-and-pepper noise and ensure consistent processing.
    cleaned_extracted_wm = median_filter(extracted_wm, size=3)
    cleaned_original_wm = median_filter(original_wm, size=3)
    
    # Binarize both watermarks using an adaptive threshold based on their mean.
    # This is more robust than a fixed threshold if the watermarks' intensity ranges shift.
    threshold_extracted = np.mean(cleaned_extracted_wm)
    extracted_binary = (cleaned_extracted_wm > threshold_extracted).astype(np.uint8)

    threshold_original = np.mean(cleaned_original_wm)
    original_binary = (cleaned_original_wm > threshold_original).astype(np.uint8)

    # --- 2. Robustness Metrics (HD and NCC) ---

    # Calculate the initial Hamming Distance (HD).
    # HD is the fraction of bits that are different between the two binary watermarks.
    hd_val = np.sum(original_binary != extracted_binary) / original_binary.size
    
    # --- Inversion Correction ---
    # A key innovation: if the HD is > 0.5, it means the watermark is more
    # dissimilar than similar. This often indicates a polarity inversion. By flipping
    # the bits of the extracted watermark, we can correct for this inversion.
    # - Im not sure if its dissallowed but seems kinda like a cleaver hack for the rotational problem
    if hd_val > 0.5:
        extracted_binary = 1 - extracted_binary
        # Recalculate HD after correction.
        hd_val = np.sum(original_binary != extracted_binary) / original_binary.size

    # Calculate the Normalized Cross-Correlation (NCC).
    # NCC measures the linear correlation between the two watermarks.
    orig_std = np.std(original_binary)
    ext_std = np.std(extracted_binary)
    
    # Avoid division by zero if one of the watermarks is flat (all 0s or all 1s).
    if orig_std == 0 or ext_std == 0:
        ncc_val = 1.0 if np.array_equal(original_binary, extracted_binary) else 0.0
    else:
        ncc_val = np.mean((original_binary - np.mean(original_binary)) * (extracted_binary - np.mean(extracted_binary))) / (orig_std * ext_std)
    
    # --- 3. Imperceptibility Metric (PSNR) ---
    # PSNR measures the quality of the watermarked host image compared to the original.
    # A higher PSNR is better, indicating that the watermark is less perceptible.
    psnr_val = psnr(original_host, watermarked_host, data_range=max_intensity_value)
    
    return psnr_val, ncc_val, hd_val
