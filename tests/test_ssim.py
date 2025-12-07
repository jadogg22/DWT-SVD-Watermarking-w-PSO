# tests/test_ssim.py
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage import io
from skimage.util import random_noise
import unittest
import os

class TestSSIM(unittest.TestCase):

    def setUp(self):
        """Load a real image for testing."""
        self.image_path = 'kodim01.png'
        if not os.path.exists(self.image_path):
            self.skipTest(f"{self.image_path} not found, skipping SSIM tests with real images.")
        
        # Load as uint8 [0, 255]
        self.image = (io.imread(self.image_path, as_gray=True) * 255).astype(np.uint8)
        print(f"\nImage loaded: dtype={self.image.dtype}, min={self.image.min()}, max={self.image.max()}")

    def test_ssim_identical_real(self):
        """Test SSIM with a real image against itself."""
        ssim_val, _ = ssim(self.image, self.image, data_range=255, full=True)
        self.assertAlmostEqual(ssim_val, 1.0, places=6)

    def test_ssim_noisy_real(self):
        """Test SSIM with a real image and a noisy version."""
        noisy_image = (random_noise(self.image, mode='gaussian', var=0.01) * 255).astype(np.uint8)
        
        ssim_val, _ = ssim(self.image, noisy_image, data_range=255, full=True)
        print(f"\nSSIM (real image, noisy): {ssim_val}")
        self.assertGreater(ssim_val, 0.6)

    def test_ssim_very_different_real(self):
        """Test SSIM with a real image and its inverse."""
        inverted_image = 255 - self.image
        
        ssim_val, _ = ssim(self.image, inverted_image, data_range=255, full=True)
        print(f"SSIM (real image, inverted): {ssim_val}")
        self.assertLess(ssim_val, 0.2)

if __name__ == '__main__':
    unittest.main()
