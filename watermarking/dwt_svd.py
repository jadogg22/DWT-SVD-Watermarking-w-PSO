# watermarking/dwt_svd.py
import numpy as np
import pywt
from skimage import transform

# This script implements the core DWT-SVD (Discrete Wavelet Transform - Singular Value Decomposition)
# watermarking algorithm. This is a non-blind watermarking technique, meaning that
# information from the original host image is required to extract the watermark.

def embed_watermark(host_img, watermark_img, alpha, wavelet='haar', level=1):
    """
    Embeds a watermark into a host image using the DWT-SVD technique.

    The process involves decomposing the host image and watermark, modifying the
    singular values of a specific host image sub-band, and then reconstructing
    the image.

    Args:
        host_img (np.ndarray): The 2D numpy array of the host image.
        watermark_img (np.ndarray): The 2D numpy array of the watermark to be embedded.
                                    This should be the scrambled version.
        alpha (float): The scaling factor or embedding strength. This value is
                       optimized by the PSO algorithm to balance imperceptibility and robustness.
        wavelet (str): The type of wavelet to use for the DWT (e.g., 'haar', 'db1').
        level (int): The level of DWT decomposition. Watermark is embedded in the
                     HL sub-band of this decomposition level.

    Returns:
        tuple: A tuple containing:
            - watermarked_img (np.ndarray): The image with the watermark embedded.
            - non_blind_keys (tuple): A tuple of matrices (U_H, S_H_orig, V_H, U_W, V_W, original_coeffs_structure)
                                      required for the non-blind extraction process.
    """
    # 1. DWT Decomposition of the Host Image
    # Decompose the host image into multiple levels.
    # The output is a list of coefficients: [cA_n, (cH_n, cV_n, cD_n), ..., (cH_1, cV_1, cD_1)]
    coeffs_list = pywt.wavedec2(host_img, wavelet, level=level)
    
    # Get a mutable copy of the detail coefficients for the target level.
    # The detail coefficients for level `n` are at index `-n`.
    target_level_details = list(coeffs_list[-level])
    HL_target = target_level_details[0]

    # 2. SVD on the HL Sub-band of the Host Image at the target level
    U_H, S_H_orig, V_H = np.linalg.svd(HL_target)
    
    # 3. SVD on the Scrambled Watermark
    U_W, S_W, V_W = np.linalg.svd(watermark_img)

    # 4. Modify the Singular Values
    min_len = min(len(S_H_orig), len(S_W))
    S_H_prime = S_H_orig.copy()
    S_H_prime[:min_len] += alpha * S_W[:min_len]

    # 5. Reconstruct the Modified HL Sub-band
    S_H_diag = np.zeros(HL_target.shape)
    np.fill_diagonal(S_H_diag, S_H_prime)
    HL_prime = U_H @ S_H_diag @ V_H

    # 6. Reconstruct the DWT coefficients list
    # This is the corrected, simpler logic: modify the list in-place.
    target_level_details[0] = HL_prime
    coeffs_list[-level] = tuple(target_level_details)

    # 7. Inverse DWT Reconstruction
    watermarked_img = pywt.waverec2(coeffs_list, wavelet)
    
    # Ensure the watermarked image has the same dimensions as the original host image.
    # This is crucial for metrics calculation (e.g., PSNR) which expects identical shapes.
    if watermarked_img.shape != host_img.shape:
        # Use anti_aliasing=True for quality, as this is not an attack.
        watermarked_img = transform.resize(watermarked_img, host_img.shape, anti_aliasing=True)

    # 8. Pack Keys for Extraction
    # We need the original U_H, S_H_orig, V_H (from the host HL band)
    # and U_W, V_W (from the watermark).
    # We also need the original coefficients structure to correctly rebuild it during extraction.
    non_blind_keys = (U_H, S_H_orig, V_H, U_W, V_W, coeffs_list)

    return watermarked_img, non_blind_keys

def extract_watermark(watermarked_img, non_blind_keys, alpha, watermark_shape, wavelet='haar', level=1):
    """
    Extracts an embedded watermark from a watermarked image using DWT-SVD.

    This is a non-blind method that requires keys from the embedding process.

    Args:
        watermarked_img (np.ndarray): The watermarked image.
        non_blind_keys (tuple): A tuple of matrices (U_H, S_H_orig, V_H, U_W, V_W, original_coeffs_structure)
                                generated during the embedding process.
        alpha (float): The scaling factor used during embedding.
        watermark_shape (tuple): The shape of the original watermark image (e.g., (64, 64)).
        wavelet (str): The wavelet type used for DWT.
        level (int): The level of DWT decomposition used.

    Returns:
        np.ndarray: The extracted (and still scrambled) watermark.
    """
    U_H, S_H_orig, V_H, U_W, V_W, original_coeffs_structure = non_blind_keys

    # 1. DWT Decomposition of the Watermarked Image
    # Decompose the watermarked image to the specified level.
    coeffs_W_list = pywt.wavedec2(watermarked_img, wavelet, level=level)
    
    # Extract the HL band from the target level of the watermarked image's DWT.
    HL_W_target = coeffs_W_list[-level][0]
    
    # 2. SVD on the watermarked HL sub-band
    _U_W_ext, S_H_prime, _V_W_ext = np.linalg.svd(HL_W_target)

    # 3. Recover the Singular Values of the Watermark
    # This reverses the embedding formula: S_W_extracted = (S_H' - S_H_orig) / alpha
    min_len = min(len(S_H_orig), len(S_H_prime))
    
    # Handle the edge case where alpha is zero to avoid division by zero.
    if np.isclose(alpha, 0):
        S_W_extracted = np.zeros(min_len)
    else:
        S_W_extracted = (S_H_prime[:min_len] - S_H_orig[:min_len]) / alpha
    
    # 4. Reconstruct the Scrambled Watermark
    # The extracted singular values are used with the U and V matrices of the *original*
    # watermark to reconstruct the scrambled watermark.
    S_W_diag = np.zeros(watermark_shape)
    np.fill_diagonal(S_W_diag, S_W_extracted)
    
    scrambled_watermark_retrieved = U_W @ S_W_diag @ V_W

    return scrambled_watermark_retrieved
