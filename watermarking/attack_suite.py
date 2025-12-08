# watermarking/attack_suite.py
from . import attacks
import logging

from typing import Dict, Tuple, Callable, Any

def get_default_attacks() -> Dict[str, Tuple[Callable, Dict[str, Any]]]:
    """
    Returns a dictionary of the default attack suite.

    The keys are the attack names, and the values are tuples containing:
    - The attack function from the `watermarking.attacks` module.
    - A dictionary of parameters for that function.
    """
    logger = logging.getLogger("global")
    attack_configs = {
        "gaussian_noise_0.1": ('add_gaussian_noise', {'sigma': 0.1}),
        "gaussian_noise_0.2": ('add_gaussian_noise', {'sigma': 0.2}),
        "gaussian_noise_0.3": ('add_gaussian_noise', {'sigma': 0.3}),
        "gaussian_noise_0.4": ('add_gaussian_noise', {'sigma': 0.4}),
        "rotation_10": ('apply_rotation', {'angle': 10}),
        "rotation_20": ('apply_rotation', {'angle': 20}),
        "rotation_30": ('apply_rotation', {'angle': 30}),
        "rotation_60": ('apply_rotation', {'angle': 60}),
        "median_filter_3x3": ('apply_median_filter', {'disk_size': 1}),
        "median_filter_5x5": ('apply_median_filter', {'disk_size': 2}),
        "median_filter_7x7": ('apply_median_filter', {'disk_size': 3}),
        "cropping_25px": ('apply_cropping', {'crop_fraction': 25/512}),
        "cropping_50px": ('apply_cropping', {'crop_fraction': 50/512}),
        "cropping_100px": ('apply_cropping', {'crop_fraction': 100/512}),
        "jpeg_45": ('apply_jpeg_compression', {'quality': 45}),
        "jpeg_50": ('apply_jpeg_compression', {'quality': 50}),
        "jpeg_70": ('apply_jpeg_compression', {'quality': 70}),
        "resize_256x256": ('apply_resize', {'target_size': (256, 256)}),
        "resize_128x128": ('apply_resize', {'target_size': (128, 128)}),
        "salt_pepper_0.01": ('apply_salt_pepper_noise', {'amount': 0.01}),
        "salt_pepper_0.05": ('apply_salt_pepper_noise', {'amount': 0.05}),
        "salt_pepper_0.1": ('apply_salt_pepper_noise', {'amount': 0.1}),
    }
    
    attacks_to_apply = {}
    for name, (func_name, params) in attack_configs.items():
        try:
            func = getattr(attacks, func_name)
            attacks_to_apply[name] = (func, params)
        except AttributeError:
            logger.warning(f"Attack function '{func_name}' not found in 'watermarking.attacks' module. Skipping '{name}'.")
            
    return attacks_to_apply
