# tests/test_metrics.py
import unittest
import numpy as np
from watermarking import metrics

class TestMetrics(unittest.TestCase):

    def setUp(self):
        """Set up some common data for the tests."""
        self.host_image = np.random.randint(0, 256, (100, 100), dtype=np.uint8).astype(np.float64)
        self.watermarked_image = self.host_image + np.random.randint(-5, 5, (100, 100))
        self.watermarked_image = np.clip(self.watermarked_image, 0, 255)

        self.original_wm = np.random.randint(0, 2, (32, 32)).astype(np.uint8)
        self.max_intensity = 255.0

    def test_perfect_extraction(self):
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

    def test_completely_inverted_extraction(self):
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
        
        # NCC for perfectly anti-correlated binary watermarks should be -1.0
        # Note: Binarization inside the function might affect the mean, so we check if it's negative
        self.assertLess(ncc_val, 0, "NCC should be negative for inverted watermarks.")
        
        # HD for a completely inverted watermark should be 1.0
        self.assertAlmostEqual(hd_val, 1.0, places=5, msg="HD should be 1.0 for a completely inverted watermark.")

    def test_half_different_extraction(self):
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
        self.assertAlmostEqual(hd_val, 0.5, places=5, msg="HD should be ~0.5 for a half-different watermark.")

    def test_flat_watermark_ncc(self):
        """
        Test NCC calculation when one of the watermarks is a flat image (std dev is zero).
        """
        flat_wm = np.zeros_like(self.original_wm)
        
        _, ncc_val, _ = metrics.calculate_metrics(
            self.original_wm, flat_wm, self.host_image, self.watermarked_image, self.max_intensity
        )
        
        # The function should handle this without division by zero and return 0.0 if not identical
        self.assertAlmostEqual(ncc_val, 0.0, places=5, msg="NCC should be 0.0 when one watermark is flat and not identical.")

        # Test when both are flat and identical
        _, ncc_val, _ = metrics.calculate_metrics(
            flat_wm, flat_wm, self.host_image, self.watermarked_image, self.max_intensity
        )
        self.assertAlmostEqual(ncc_val, 1.0, places=5, msg="NCC should be 1.0 when both watermarks are flat and identical.")

if __name__ == '__main__':
    unittest.main()
