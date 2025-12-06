# watermarking/dwt_svd.py
import numpy as np
import pywt

def embed_watermark(host_img, watermark_img, alpha, wavelet='haar', level=1):
    """
    Embeds the watermark into the host image using DWT-SVD.

    the main steps are:
    1. Perform DWT on the host image to decompose it into sub-bands
    2. Apply SVD on the selected sub-band (usually HL)
    3. Apply SVD on the watermark image
    4. Modify the singular values of the host sub-band with those of the watermark
    5. Reconstruct the modified sub-band and perform inverse DWT to get the water
    marked image.


    Parameters:
    - host_img: 2D numpy array of the host image.
    - watermark_img: 2D numpy array of the watermark image (scrambled).
    - alpha: Scaling factor for embedding.
    - wavelet: Wavelet type for DWT.
    - level: Level of DWT decomposition.
    Returns:
    - watermarked_img: 2D numpy array of the watermarked image.
    - non_blind_keys: Tuple of keys needed for extraction.
    

    """
    # DWT Decomposition of the Host Image
    coeffs = pywt.wavedec2(host_img, wavelet, level=level)
    LL, (HL, LH, HH) = coeffs
    
    # SVD on the HL Sub-band
    U_H, S_H_orig, V_H = np.linalg.svd(HL)
    
    # SVD on the Scrambled Watermark
    U_W, S_W, V_W = np.linalg.svd(watermark_img)

    # Modify the Singular Values of the Host Sub-band
    min_len = min(len(S_H_orig), len(S_W))
    S_H_prime = S_H_orig.copy()
    S_H_prime[:min_len] += alpha * S_W[:min_len]

    # Reconstruct the Modified Sub-band
    S_H_diag = np.zeros(HL.shape)
    np.fill_diagonal(S_H_diag, S_H_prime)
    HL_prime = U_H @ S_H_diag @ V_H

    # Inverse DWT Reconstruction
    coeffs_prime = LL, (HL_prime, LH, HH)
    watermarked_img = pywt.waverec2(coeffs_prime, wavelet)
    
    # Pack keys for extraction
    non_blind_keys = (U_H, S_H_orig, V_H, U_W, V_W)

    return watermarked_img, non_blind_keys

def extract_watermark(watermarked_img, non_blind_keys, alpha, watermark_shape, wavelet='haar', level=1):
    """
    Extracts the watermark from the watermarked image.

    Parameters:
    - watermarked_img: 2D numpy array of the watermarked image.
    - non_blind_keys: Tuple of keys from the embedding process.
    - alpha: Scaling factor used during embedding.
    - watermark_shape: Shape of the original watermark image.
    - wavelet: Wavelet type for DWT.
    - level: Level of DWT decomposition.
    Returns:
    - scrambled_watermark_retrieved: 2D numpy array of the extracted scrambled watermark
    """
    U_H, S_H_orig, V_H, U_W, V_W = non_blind_keys

    # DWT Decomposition of the Watermarked Image
    coeffs_W = pywt.wavedec2(watermarked_img, wavelet, level=level)
    LL_W, (HL_W, LH_W, HH_W) = coeffs_W
    
    # SVD on the watermarked sub-band
    _U_W_ext, S_H_prime, _V_W_ext = np.linalg.svd(HL_W)

    # Recover the singular values of the watermark
    min_len = min(len(S_H_orig), len(S_H_prime))
    
    # Handle the case where alpha is close to zero
    if np.isclose(alpha, 0):
        S_W_extracted = np.zeros(min_len)
    else:
        S_W_extracted = (S_H_prime[:min_len] - S_H_orig[:min_len]) / alpha
    
    # Reconstruct the *scrambled* watermark
    S_W_diag = np.zeros(watermark_shape)
    np.fill_diagonal(S_W_diag, S_W_extracted)
    
    scrambled_watermark_retrieved = U_W @ S_W_diag @ V_W

    return scrambled_watermark_retrieved
