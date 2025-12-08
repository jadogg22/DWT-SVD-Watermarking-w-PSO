# tests/test_attacks.py
import unittest
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

from watermarking import attacks

from typing import Callable, Any

class TestAttacks(unittest.TestCase):

    def setUp(self) -> None:
        """Set up a standard image to be used for all attack tests."""
        self.original_image = np.random.randint(0, 256, (256, 256)).astype(np.float64)
        self.max_intensity = 255.0

    def _test_attack(self, attack_func: Callable, attack_name: str, **params: Any) -> None:
        """
        Generic helper to test an attack for its effects, dtype consistency, and non-idempotency.
        """
        # 1. Apply the attack
        attacked_image = attack_func(self.original_image.copy(), **params)
        
        # 2. Assert that the image was actually changed
        self.assertFalse(np.array_equal(self.original_image, attacked_image),
                         f"The {attack_name} attack did not change the image.")

        # 3. Assert that the data type remains consistent
        self.assertEqual(self.original_image.dtype, attacked_image.dtype,
                         f"The {attack_name} attack changed the image dtype from {self.original_image.dtype} to {attacked_image.dtype}.")

        # 4. Assert non-idempotency (applying it twice is different from once)
        attacked_twice = attack_func(attacked_image.copy(), **params)
        self.assertFalse(np.array_equal(attacked_image, attacked_twice),
                         f"The {attack_name} attack appears to be idempotent (f(f(x)) == f(x)).")

        # 5. Calculate and log the "damage score"
        damage_score = psnr(self.original_image, attacked_image, data_range=self.max_intensity)
        self.assertTrue(np.isfinite(damage_score), f"PSNR for {attack_name} should be finite.")
        self.assertLess(damage_score, 60.0, f"PSNR for {attack_name} should be less than 60 dB, indicating change.")
        
    def test_all_attacks(self) -> None:
        """
        Runs a suite of tests on all standard attacks to ensure they meet the criteria.
        """
        self._test_attack(attacks.add_gaussian_noise, "Gaussian Noise", sigma=0.05)
        self._test_attack(attacks.apply_rotation, "Rotation", angle=5)
        self._test_attack(attacks.apply_cropping, "Cropping", crop_fraction=0.25)
        self._test_attack(attacks.apply_jpeg_compression, "JPEG Compression", quality=50)
        self._test_attack(attacks.apply_median_filter, "Median Filter", disk_size=1)
        self._test_attack(attacks.apply_resize, "Resize", target_size=(128, 128))
        self._test_attack(attacks.apply_salt_pepper_noise, "Salt & Pepper", amount=0.05)

if __name__ == '__main__':
    # This allows running the tests directly from the file
    unittest.main(verbosity=2)
