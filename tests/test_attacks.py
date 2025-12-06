# tests/test_attacks.py
import unittest
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

from watermarking import attacks

class TestAttacks(unittest.TestCase):

    def setUp(self):
        """Set up a standard image to be used for all attack tests."""
        self.original_image = np.random.randint(0, 256, (256, 256)).astype(np.float64)
        self.max_intensity = 255.0

    def _test_and_score_attack(self, attacked_image, attack_name):
        """Helper function to test and score a single attack."""
        
        # 1. Assert that the image was actually changed
        self.assertFalse(np.array_equal(self.original_image, attacked_image),
                         f"The {attack_name} attack did not change the image.")

        # 2. Calculate the PSNR "damage score"
        # A lower PSNR means more damage. A perfect image has inf PSNR.
        damage_score = psnr(self.original_image, attacked_image, data_range=self.max_intensity)
        
        # 3. Assert that the PSNR is a finite number below a high threshold (e.g., 60 dB)
        # This proves the image is not identical but also not completely corrupted.
        self.assertTrue(np.isfinite(damage_score), f"PSNR for {attack_name} should be finite.")
        self.assertLess(damage_score, 60.0, f"PSNR for {attack_name} should be less than 60 dB, indicating change.")
        
        # 4. Print the score for the user
        print(f"  - Attack: {attack_name:<20} | Damage Score (PSNR): {damage_score:.2f} dB")
        
        return damage_score

    def test_gaussian_noise(self):
        """Tests the Gaussian noise attack and scores its damage."""
        attacked_image = attacks.add_gaussian_noise(self.original_image, sigma=0.05)
        self._test_and_score_attack(attacked_image, "Gaussian Noise")

    def test_rotation(self):
        """Tests the rotation attack and scores its damage."""
        attacked_image = attacks.apply_rotation(self.original_image, angle=5)
        self._test_and_score_attack(attacked_image, "Rotation")

    def test_cropping(self):
        """Tests the cropping attack and scores its damage."""
        attacked_image = attacks.apply_cropping(self.original_image, crop_fraction=0.25)
        self._test_and_score_attack(attacked_image, "Cropping")

    def test_jpeg_compression(self):
        """Tests the JPEG compression attack and scores its damage."""
        attacked_image = attacks.apply_jpeg_compression(self.original_image, quality=50)
        self._test_and_score_attack(attacked_image, "JPEG Compression")

if __name__ == '__main__':
    # This allows running the tests directly from the file
    print("\n--- Scoring Attack Damage ---")
    unittest.main(verbosity=0)
