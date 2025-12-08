"""
This module defines a default suite of attacks to be used for evaluating the
robustness of the watermarking scheme. It provides a convenient way to manage
and access the various attack functions and their parameters.
"""

from . import attacks
import logging
from typing import Dict, Tuple, Callable, Any

def get_default_attacks() -> Dict[str, Tuple[Callable, Dict[str, Any]]]:
    """
    Returns a dictionary of the default attack suite.

    This function constructs a dictionary where keys are descriptive attack names
    and values are tuples containing:
    - The attack function from the `watermarking.attacks` module.
    - A dictionary of parameters to be passed to that function.

    Returns:
        Dict[str, Tuple[Callable, Dict[str, Any]]]: The dictionary of attack configurations.
    """
    logger = logging.getLogger("global")

    # A dictionary mapping descriptive names to attack functions and their parameters.
    # Using the function objects directly instead of strings is more robust, as it
    # allows for static analysis and will raise an error if a function is renamed or removed.
    attack_configs = {
        "gaussian_noise_0.1": (attacks.add_gaussian_noise, {'sigma': 0.1}),
        "gaussian_noise_0.2": (attacks.add_gaussian_noise, {'sigma': 0.2}),
        "gaussian_noise_0.3": (attacks.add_gaussian_noise, {'sigma': 0.3}),
        "gaussian_noise_0.4": (attacks.add_gaussian_noise, {'sigma': 0.4}),
        "rotation_10": (attacks.apply_rotation, {'angle': 10}),
        "rotation_20": (attacks.apply_rotation, {'angle': 20}),
        "rotation_30": (attacks.apply_rotation, {'angle': 30}),
        "rotation_60": (attacks.apply_rotation, {'angle': 60}),
        "smoothing_filter_1": (attacks.apply_smoothing_filter, {'sigma': 1}),
        "smoothing_filter_2": (attacks.apply_smoothing_filter, {'sigma': 2}),
        "smoothing_filter_3": (attacks.apply_smoothing_filter, {'sigma': 3}),
        "cropping_25px": (attacks.apply_cropping, {'crop_fraction': 25/512}),
        "cropping_50px": (attacks.apply_cropping, {'crop_fraction': 50/512}),
        "cropping_100px": (attacks.apply_cropping, {'crop_fraction': 100/512}),
        "jpeg_45": (attacks.apply_jpeg_compression, {'quality': 45}),
        "jpeg_50": (attacks.apply_jpeg_compression, {'quality': 50}),
        "jpeg_70": (attacks.apply_jpeg_compression, {'quality': 70}),
        "resize_256x256": (attacks.apply_resize, {'target_size': (256, 256)}),
        "resize_128x128": (attacks.apply_resize, {'target_size': (128, 128)}),
        "salt_pepper_0.01": (attacks.apply_salt_pepper_noise, {'amount': 0.01}),
        "salt_pepper_0.05": (attacks.apply_salt_pepper_noise, {'amount': 0.05}),
        "salt_pepper_0.1": (attacks.apply_salt_pepper_noise, {'amount': 0.1}),
    }
    
    # This loop validates that the functions exist and builds the final dictionary.
    # While we are now using function objects directly, this structure could be
    # useful for more complex validation in the future.
    attacks_to_apply = {}
    for name, (func, params) in attack_configs.items():
        if callable(func):
            attacks_to_apply[name] = (func, params)
        else:
            logger.warning(f"Attack function for '{name}' is not callable. Skipping.")
            
    return attacks_to_apply
