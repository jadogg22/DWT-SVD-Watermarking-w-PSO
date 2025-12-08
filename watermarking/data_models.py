# watermarking/data_models.py
from dataclasses import dataclass
from typing import Optional

@dataclass
class AttackResult:
    """
    Represents the results of applying a specific attack to a watermarked image,
    including various metric scores and contextual information.
    """
    name: str
    psnr: float
    ncc: float
    hd: float
    ssim: float
    alpha: float
    image: str # The basename of the host image (e.g., 'kodim01.png')

    # Optional fields for no_attack scenario or if certain metrics are not applicable
    attack_params: Optional[dict] = None # Parameters used for the specific attack
    
