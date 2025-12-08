"""
This module defines the data structures used for storing and organizing the results
of the watermarking evaluation. Using dataclasses provides a clean and readable way
to represent complex data.
"""
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class AttackResult:
    """
    Represents the results of applying a specific attack to a watermarked image.

    This dataclass holds all the relevant metrics and contextual information for a
    single evaluation run, making it easy to store, process, and analyze the results.
    """
    # The name of the attack (e.g., 'gaussian_noise_0.1').
    name: str
    
    # Peak Signal-to-Noise Ratio (PSNR) - measures imperceptibility.
    psnr: float
    
    # Normalized Cross-Correlation (NCC) - measures watermark similarity.
    ncc: float
    
    # Hamming Distance (HD) - measures bit-wise difference of the watermark.
    hd: float
    
    # The alpha (strength) value used for embedding the watermark.
    alpha: float
    
    # The basename of the host image file (e.g., 'kodim01.png').
    image: str
    
    # Optional dictionary of parameters used for the specific attack.
    attack_params: Optional[Dict[str, Any]] = None

