# tests/test_metrics.py
import unittest
import numpy as np
from watermarking import metrics

class TestMetrics(unittest.TestCase):

    def setUp(self) -> None:
        """Set up some common data for the tests."""
        self.host_image = np.random.randint(0, 256, (100, 100), dtype=np.uint8).astype(np.float64)
        self.watermarked_image = self.host_image + np.random.randint(-5, 5, (100, 100))
        self.watermarked_image = np.clip(self.watermarked_image, 0, 255)

        self.original_wm = np.random.randint(0, 2, (32, 32)).astype(np.uint8)
        self.max_intensity = 255.0

    def test_perfect_extraction(self) -> None:
        """
        Test metrics when the extracted watermark is identical to the original.
        """
        psnr_val, ncc_val, hd_val = metrics.calculate_metrics(
            self.original_wm, self.original_wm, self.host_image, self.host_image, self.max_intensity
        )
        
        # PSNR for identical images should be infinity
        self.assertEqual(psnr_val, float('inf'), "PSNR should be infinite for identical host images.")
        # NCC for identical watermarks should be 1.0
        self.assertAlmostEqual(ncc_val, 1.0, places=5, msg="NCC should be 1.0 for identical watermarks.")
        # HD for identical watermarks should be 0.0
        self.assertAlmostEqual(hd_val, 0.0, places=5, msg="HD should be 0.0 for identical watermarks.")

    def test_completely_inverted_extraction(self) -> None:
        """
        Test metrics when the extracted watermark is the exact inverse of the original.
        """
        # Create a perfectly inverted watermark (0s become 1s, 1s become 0s)
        inverted_wm = 1 - self.original_wm
        
        psnr_val, ncc_val, hd_val = metrics.calculate_metrics(
            self.original_wm, inverted_wm, self.host_image, self.watermarked_image, self.max_intensity
        )

        # PSNR should be some finite value
        self.assertTrue(np.isfinite(psnr_val), "PSNR should be a finite value for different host images.")
        
        # With the inversion correction, the NCC should now be close to 1.0.
        self.assertGreater(ncc_val, 0.9, "NCC should be close to 1.0 for a corrected inverted watermark.")
        
        # HD for a completely inverted watermark should be 1.0
        self.assertAlmostEqual(hd_val, 0.0, places=5, msg="HD should be 0.0 for a corrected inverted watermark.")

    def test_half_different_extraction(self) -> None:
        """
        Test HD when exactly half the watermark is incorrect.
        """
        modified_wm = self.original_wm.copy().flatten()
        half_len = len(modified_wm) // 2
        
        # Invert the first half of the bits
        modified_wm[:half_len] = 1 - modified_wm[:half_len]
        modified_wm = modified_wm.reshape(self.original_wm.shape)
        
        _, _, hd_val = metrics.calculate_metrics(
            self.original_wm, modified_wm, self.host_image, self.watermarked_image, self.max_intensity
        )
        
        # HD should be approximately 0.5
        self.assertAlmostEqual(hd_val, 0.5, places=1, msg="HD should be ~0.5 for a half-different watermark.")

    def test_flat_watermark_ncc(self) -> None:
        """
        Test NCC calculation when one of the watermarks is a flat image (std dev is zero).
        """
        flat_wm = np.zeros_like(self.original_wm)
        
        _, ncc_val, _ = metrics.calculate_metrics(
            self.original_wm, flat_wm, self.host_image, self.watermarked_image, self.max_intensity
        )
        
        self.assertAlmostEqual(ncc_val, 0.0, places=5, msg="NCC should be 0.0 when one watermark is flat and not identical.")

        _, ncc_val, _ = metrics.calculate_metrics(
            flat_wm, flat_wm, self.host_image, self.watermarked_image, self.max_intensity
        )
        self.assertAlmostEqual(ncc_val, 1.0, places=5, msg="NCC should be 1.0 when both watermarks are flat and identical.")

    def test_psnr_increases_with_similarity(self) -> None:
        """
        Tests that PSNR increases as the difference between images decreases.
        """
        # Image with high noise
        noisy_image_high = self.host_image + np.random.randint(-20, 20, self.host_image.shape)
        noisy_image_high = np.clip(noisy_image_high, 0, 255)
        
        # Image with low noise
        noisy_image_low = self.host_image + np.random.randint(-2, 2, self.host_image.shape)
        noisy_image_low = np.clip(noisy_image_low, 0, 255)

        psnr_high_noise, _, _ = metrics.calculate_metrics(self.original_wm, self.original_wm, self.host_image, noisy_image_high, self.max_intensity)
        psnr_low_noise, _, _ = metrics.calculate_metrics(self.original_wm, self.original_wm, self.host_image, noisy_image_low, self.max_intensity)

        self.assertGreater(psnr_low_noise, psnr_high_noise, "PSNR for low noise image should be higher than for high noise image.")


if __name__ == '__main__':
    unittest.main()
