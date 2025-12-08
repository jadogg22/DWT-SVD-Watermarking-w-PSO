import numpy as np
import pywt
from skimage import transform
from typing import Dict, Tuple, Any

def embed_watermark(host_img: np.ndarray, watermark_img: np.ndarray, alpha: float, wavelet: str = 'haar', level: int = 1) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Embeds a watermark into BOTH the HL and LH sub-bands of the host image.
    This dual-band strategy improves robustness as described in the reference paper.
    """
    # 1. DWT Decomposition
    coeffs_list = pywt.wavedec2(host_img, wavelet, level=level)
    
    # coeffs_list[-level] is a tuple (HL, LH, HH)
    # We convert to list to modify it
    target_level_details = list(coeffs_list[-level])
    HL_target = target_level_details[0]
    LH_target = target_level_details[1]

    # 2. SVD on Host Sub-bands and Watermark
    U_H_HL, S_H_HL_orig, V_H_HL = np.linalg.svd(HL_target)
    U_H_LH, S_H_LH_orig, V_H_LH = np.linalg.svd(LH_target)
    
    U_W, S_W, V_W = np.linalg.svd(watermark_img)

    # 3. Modify Singular Values for BOTH bands
    # Embed in HL
    min_len_HL = min(len(S_H_HL_orig), len(S_W))
    S_H_HL_prime = S_H_HL_orig.copy()
    S_H_HL_prime[:min_len_HL] += alpha * S_W[:min_len_HL]

    # Embed in LH
    min_len_LH = min(len(S_H_LH_orig), len(S_W))
    S_H_LH_prime = S_H_LH_orig.copy()
    S_H_LH_prime[:min_len_LH] += alpha * S_W[:min_len_LH]

    # 4. Reconstruct Sub-bands
    # Reconstruct HL
    S_H_HL_diag = np.zeros(HL_target.shape)
    np.fill_diagonal(S_H_HL_diag, S_H_HL_prime)
    HL_prime = U_H_HL @ S_H_HL_diag @ V_H_HL

    # Reconstruct LH
    S_H_LH_diag = np.zeros(LH_target.shape)
    np.fill_diagonal(S_H_LH_diag, S_H_LH_prime)
    LH_prime = U_H_LH @ S_H_LH_diag @ V_H_LH

    # Update coefficients
    target_level_details[0] = HL_prime
    target_level_details[1] = LH_prime
    coeffs_list[-level] = tuple(target_level_details)

    # 5. Inverse DWT
    watermarked_img = pywt.waverec2(coeffs_list, wavelet)
    
    # Resize to match original shape if needed (handling padding issues)
    if watermarked_img.shape != host_img.shape:
        watermarked_img = transform.resize(watermarked_img, host_img.shape, anti_aliasing=True)

    # 6. Pack Keys (We now need keys for both bands)
    non_blind_keys = {
        "U_H_HL": U_H_HL, "S_H_HL_orig": S_H_HL_orig, "V_H_HL": V_H_HL,
        "U_H_LH": U_H_LH, "S_H_LH_orig": S_H_LH_orig, "V_H_LH": V_H_LH,
        "U_W": U_W, "V_W": V_W
    }
    return watermarked_img, non_blind_keys

def extract_watermark(watermarked_img: np.ndarray, non_blind_keys: Dict[str, Any], alpha: float, watermark_shape: tuple, wavelet: str = 'haar', level: int = 1) -> np.ndarray:
    """
    Extracts the watermark from both HL and LH bands and averages the result.
    This averaging cancels out noise and improves the Hamming Distance score.
    """
    # Unpack Keys
    U_W = non_blind_keys['U_W']
    V_W = non_blind_keys['V_W']
    
    # 1. DWT of Watermarked Image
    coeffs_W_list = pywt.wavedec2(watermarked_img, wavelet, level=level)
    HL_W_target = coeffs_W_list[-level][0]
    LH_W_target = coeffs_W_list[-level][1]
    
    # --- Extraction from HL Band ---
    U_H_HL = non_blind_keys['U_H_HL']
    S_H_HL_orig = non_blind_keys['S_H_HL_orig']
    V_H_HL = non_blind_keys['V_H_HL']
    
    _, S_H_HL_prime, _ = np.linalg.svd(HL_W_target)
    
    min_len_HL = min(len(S_H_HL_orig), len(S_H_HL_prime))
    if np.isclose(alpha, 0):
        S_W_extracted_HL = np.zeros(min_len_HL)
    else:
        # Inverse equation: S_W = (S_marked - S_orig) / alpha
        S_W_extracted_HL = (S_H_HL_prime[:min_len_HL] - S_H_HL_orig[:min_len_HL]) / alpha
    
    # Reconstruct W_HL
    S_W_diag_HL = np.zeros(watermark_shape)
    np.fill_diagonal(S_W_diag_HL, S_W_extracted_HL)
    watermark_HL = U_W @ S_W_diag_HL @ V_W

    # --- Extraction from LH Band ---
    U_H_LH = non_blind_keys['U_H_LH']
    S_H_LH_orig = non_blind_keys['S_H_LH_orig']
    V_H_LH = non_blind_keys['V_H_LH']
    
    _, S_H_LH_prime, _ = np.linalg.svd(LH_W_target)
    
    min_len_LH = min(len(S_H_LH_orig), len(S_H_LH_prime))
    if np.isclose(alpha, 0):
        S_W_extracted_LH = np.zeros(min_len_LH)
    else:
        S_W_extracted_LH = (S_H_LH_prime[:min_len_LH] - S_H_LH_orig[:min_len_LH]) / alpha

    # Reconstruct W_LH
    S_W_diag_LH = np.zeros(watermark_shape)
    np.fill_diagonal(S_W_diag_LH, S_W_extracted_LH)
    watermark_LH = U_W @ S_W_diag_LH @ V_W
    
    # --- Fusion (Averaging) ---
    # This is the "secret sauce" for robustness. If noise ruins one band, 
    # the other might survive. Averaging them stabilizes the result.
    final_watermark = (watermark_HL + watermark_LH) / 2.0
    
    return final_watermark
