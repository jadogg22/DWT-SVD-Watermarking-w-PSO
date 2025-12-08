# tests/test_dwt_svd.py
import unittest
import numpy as np
from watermarking import dwt_svd, metrics

class TestDwtSvd(unittest.TestCase):

    def setUp(self) -> None:
        """Set up common data for the tests."""
        self.host_image = np.random.randint(0, 256, (256, 256)).astype(np.float64)
        self.watermark = np.random.randint(0, 2, (64, 64)).astype(np.float64)
    
    def test_embed_extract_consistency(self) -> None:
        """
        Tests if embedding and then extracting a watermark yields a result very close to the original.
        This is an integration test for the module.
        """
        alpha = 2.5
        
        # Embed
        watermarked_image, keys = dwt_svd.embed_watermark(
            self.host_image, self.watermark, alpha
        )
        watermarked_image_clipped = np.clip(watermarked_image, 0, 255)
        
        # Extract
        extracted_watermark = dwt_svd.extract_watermark(
            watermarked_image_clipped, keys, alpha, self.watermark.shape
        )
        
        # Calculate metrics to check similarity
        # We don't need PSNR here, so we can pass dummy host images
        psnr_val, ncc_val, hd_val = metrics.calculate_metrics(
            original_wm=self.watermark,
            extracted_wm=extracted_watermark,
            original_host=self.host_image,
            watermarked_host=watermarked_image_clipped
        )
        
        # The extracted watermark should be very similar to the original
        self.assertGreater(ncc_val, 0.95, "NCC should be very high for a clean extraction.")
        self.assertLess(hd_val, 0.05, "HD should be very low for a clean extraction.")

    def test_zero_alpha_extraction(self) -> None:
        """
        Tests the behavior of the extraction function when alpha is zero.
        It should not cause a division-by-zero error and should return a blank watermark.
        """
        alpha = 0.0
        
        # We need the keys from the embedding process, but the watermarked image is not needed for this test's primary goal.
        watermarked_image, keys = dwt_svd.embed_watermark(
            self.host_image, self.watermark, alpha
        )

        # The main goal is to test if extraction handles alpha=0 without division by zero
        extracted_watermark = dwt_svd.extract_watermark(
            watermarked_image, keys, alpha, self.watermark.shape
        )
        
        # The result should be an array of zeros (a blank watermark)
        expected_blank_wm = np.zeros_like(self.watermark)
        np.testing.assert_array_equal(expected_blank_wm, extracted_watermark,
                                      "Extraction with alpha=0 should result in a blank watermark.")

if __name__ == '__main__':
    unittest.main()
