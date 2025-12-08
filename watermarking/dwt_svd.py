"""
This module implements a robust, non-blind digital image watermarking scheme using a
combination of the Discrete Wavelet Transform (DWT) and Singular Value Decomposition (SVD).
This hybrid approach leverages the strengths of both techniques to achieve high levels of
imperceptibility and robustness against a wide range of attacks.

The core idea is based on the paper by I. Cox, J. Kilian, F. T. Leighton, and T. Shamoon,
"Secure spread spectrum watermarking for multimedia," which suggests that a watermark should
be embedded in the perceptually significant components of an image for it to be robust.

Key concepts used:
- DWT (Discrete Wavelet Transform): The DWT decomposes an image into different frequency
  sub-bands (LL, HL, LH, HH). Watermarking in the frequency domain is generally more
  robust than in the spatial domain. This implementation specifically targets the HL and LH
  sub-bands, which represent horizontal and vertical details, as they offer a good
  trade-off between imperceptibility and robustness.
- SVD (Singular Value Decomposition): SVD is a powerful matrix factorization technique.
  When applied to an image or a DWT sub-band, it produces singular values (S) that
  represent the image's intensity or "energy." These singular values are very stable,
  meaning that small perturbations to the image do not significantly change them.
  This stability is key to the watermark's robustness.

This implementation enhances the basic DWT-SVD scheme by embedding the watermark in *both*
the HL and LH sub-bands and then averaging the results during extraction. This "dual-band"
fusion strategy provides additional robustness, as an attack that corrupts one sub-band
may not necessarily corrupt the other to the same extent.
"""
import numpy as np
import pywt
from skimage import transform
from typing import Dict, Tuple, Any

def embed_watermark(host_img: np.ndarray, watermark_img: np.ndarray, alpha: float, wavelet: str = 'haar', level: int = 1) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Embeds a watermark into both the HL and LH sub-bands of the host image using the DWT-SVD method.

    The process involves:
    1. Decomposing the host image into frequency sub-bands using DWT.
    2. Applying SVD to the target sub-bands (HL and LH) of the host image and to the watermark.
    3. Modifying the singular values of the host's sub-bands with the singular values of the watermark.
    4. Reconstructing the sub-bands and the full image via inverse SVD and inverse DWT.

    Args:
        host_img (np.ndarray): The original image into which the watermark will be embedded.
        watermark_img (np.ndarray): The watermark image to be embedded.
        alpha (float): The scaling factor or "strength" of the watermark. A larger alpha
                       increases robustness but may decrease imperceptibility.
        wavelet (str): The type of wavelet to use for the DWT (e.g., 'haar', 'db1').
        level (int): The level of DWT decomposition.

    Returns:
        Tuple[np.ndarray, Dict[str, Any]]: A tuple containing:
            - The watermarked image as a numpy array.
            - A dictionary of "non-blind" keys required for extraction. This includes the
              SVD components of the original host image's sub-bands and the watermark.
    """
    # 1. DWT Decomposition of the Host Image
    # Decompose the host image into its frequency components.
    dwt_coeffs = pywt.wavedec2(host_img, wavelet, level=level)
    
    # The last level of decomposition contains the detail coefficients (HL, LH, HH).
    target_level_details = list(dwt_coeffs[-level])
    hl_band = target_level_details[0]
    lh_band = target_level_details[1]

    # 2. SVD on Host Sub-bands and the Watermark
    # Apply SVD to get the singular values (S), which represent the 'energy' of the sub-bands.
    U_H_HL, S_H_HL_orig, V_H_HL = np.linalg.svd(hl_band)
    U_H_LH, S_H_LH_orig, V_H_LH = np.linalg.svd(lh_band)
    
    # Also apply SVD to the watermark itself.
    U_W, S_W, V_W = np.linalg.svd(watermark_img)

    # 3. Modify Singular Values for BOTH bands
    # The core embedding formula: S_modified = S_original + alpha * S_watermark
    # This adds the watermark's 'energy' to the host's 'energy'.
    
    # Embed in HL band
    min_len_HL = min(len(S_H_HL_orig), len(S_W))
    S_H_HL_prime = S_H_HL_orig.copy()
    S_H_HL_prime[:min_len_HL] += alpha * S_W[:min_len_HL]

    # Embed in LH band
    min_len_LH = min(len(S_H_LH_orig), len(S_W))
    S_H_LH_prime = S_H_LH_orig.copy()
    S_H_LH_prime[:min_len_LH] += alpha * S_W[:min_len_LH]

    # 4. Reconstruct Watermarked Sub-bands using Inverse SVD
    # First, form a diagonal matrix from the modified singular values.
    S_H_HL_diag = np.zeros(hl_band.shape)
    np.fill_diagonal(S_H_HL_diag, S_H_HL_prime)
    # Then, reconstruct the sub-band using the original U and V matrices.
    hl_prime = U_H_HL @ S_H_HL_diag @ V_H_HL

    # Repeat for the LH band.
    S_H_LH_diag = np.zeros(lh_band.shape)
    np.fill_diagonal(S_H_LH_diag, S_H_LH_prime)
    lh_prime = U_H_LH @ S_H_LH_diag @ V_H_LH

    # 5. Update DWT Coefficients and Perform Inverse DWT
    # Replace the original HL and LH bands with the new, watermarked ones.
    target_level_details[0] = hl_prime
    target_level_details[1] = lh_prime
    dwt_coeffs[-level] = tuple(target_level_details)

    # Reconstruct the full image from the modified DWT coefficients.
    watermarked_img = pywt.waverec2(dwt_coeffs, wavelet)
    
    # The DWT process can sometimes change the image dimensions slightly due to padding.
    # We resize it back to the original host image's shape to ensure consistency.
    if watermarked_img.shape != host_img.shape:
        watermarked_img = transform.resize(watermarked_img, host_img.shape, anti_aliasing=True)

    # 6. Pack Keys for Extraction
    # This is a "non-blind" scheme, meaning we need some information from the original
    # host and watermark to perform the extraction. These are our "keys".
    non_blind_keys = {
        "U_H_HL": U_H_HL, "S_H_HL_orig": S_H_HL_orig, "V_H_HL": V_H_HL,
        "U_H_LH": U_H_LH, "S_H_LH_orig": S_H_LH_orig, "V_H_LH": V_H_LH,
        "U_W": U_W, "V_W": V_W
    }
    return watermarked_img, non_blind_keys

def extract_watermark(watermarked_img: np.ndarray, non_blind_keys: Dict[str, Any], alpha: float, watermark_shape: tuple, wavelet: str = 'haar', level: int = 1) -> np.ndarray:
    """
    Extracts the watermark from a watermarked image using the DWT-SVD method.
    This function performs the inverse of the embedding process and uses a fusion
    strategy to enhance robustness.

    The process involves:
    1. Decomposing the watermarked image into sub-bands using DWT.
    2. Applying SVD to the HL and LH sub-bands.
    3. Using the provided keys to reverse the embedding formula and extract the watermark's singular values.
    4. Reconstructing the watermark from both HL and LH bands and averaging them.

    Args:
        watermarked_img (np.ndarray): The image containing the watermark.
        non_blind_keys (Dict[str, Any]): The dictionary of keys generated during the embedding process.
        alpha (float): The watermark scaling factor used during embedding.
        watermark_shape (tuple): The shape of the original watermark (height, width).
        wavelet (str): The type of wavelet used for the DWT.
        level (int): The level of DWT decomposition.

    Returns:
        np.ndarray: The extracted watermark image.
    """
    # Unpack the necessary keys for extraction.
    U_W = non_blind_keys['U_W']
    V_W = non_blind_keys['V_W']
    
    # 1. DWT of the Watermarked Image
    coeffs_W_list = pywt.wavedec2(watermarked_img, wavelet, level=level)
    hl_w_band = coeffs_W_list[-level][0]
    lh_w_band = coeffs_W_list[-level][1]
    
    # --- Extraction from HL Band ---
    U_H_HL = non_blind_keys['U_H_HL']
    S_H_HL_orig = non_blind_keys['S_H_HL_orig']
    
    # Get the singular values of the watermarked HL band.
    _, S_H_HL_prime, _ = np.linalg.svd(hl_w_band)
    
    min_len_HL = min(len(S_H_HL_orig), len(S_H_HL_prime))
    
    # Handle the edge case where alpha is zero to avoid division by zero.
    if np.isclose(alpha, 0):
        S_W_extracted_HL = np.zeros(min_len_HL)
    else:
        # Reverse the embedding formula to extract the watermark's singular values:
        # S_W = (S_marked - S_orig) / alpha
        S_W_extracted_HL = (S_H_HL_prime[:min_len_HL] - S_H_HL_orig[:min_len_HL]) / alpha
    
    # Reconstruct the watermark from the extracted singular values.
    S_W_diag_HL = np.zeros(watermark_shape)
    np.fill_diagonal(S_W_diag_HL, S_W_extracted_HL)
    watermark_HL = U_W @ S_W_diag_HL @ V_W

    # --- Extraction from LH Band ---
    # Repeat the same process for the LH band.
    U_H_LH = non_blind_keys['U_H_LH']
    S_H_LH_orig = non_blind_keys['S_H_LH_orig']
    
    _, S_H_LH_prime, _ = np.linalg.svd(lh_w_band)
    
    min_len_LH = min(len(S_H_LH_orig), len(S_H_LH_prime))
    if np.isclose(alpha, 0):
        S_W_extracted_LH = np.zeros(min_len_LH)
    else:
        S_W_extracted_LH = (S_H_LH_prime[:min_len_LH] - S_H_LH_orig[:min_len_LH]) / alpha

    # Reconstruct the second version of the watermark.
    S_W_diag_LH = np.zeros(watermark_shape)
    np.fill_diagonal(S_W_diag_LH, S_W_extracted_LH)
    watermark_LH = U_W @ S_W_diag_LH @ V_W
    
    # --- Fusion (Averaging) ---
    # This is the "secret sauce" for robustness. By averaging the watermarks extracted
    # from two different sub-bands, we can mitigate noise and corruption that might
    # have affected one band more than the other. This simple fusion significantly
    # improves the reliability of the extraction.
    final_watermark = (watermark_HL + watermark_LH) / 2.0
    
    return final_watermark
