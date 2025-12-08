# tests/test_arnold.py
import unittest
import numpy as np
from watermarking import arnold

class TestArnoldTransform(unittest.TestCase):

    def test_reversibility_square(self) -> None:
        """
        Tests if applying the transform and then its inverse returns the original square image.
        """
        # Create a simple 10x10 square image
        original_image = np.random.randint(0, 256, (10, 10), dtype=np.uint8)
        iterations = 5

        # Apply the forward and inverse transforms
        scrambled = arnold.arnold_transform(original_image, iterations)
        unscrambled = arnold.inverse_arnold_transform(scrambled, iterations)

        # The result should be identical to the original
        np.testing.assert_array_equal(original_image, unscrambled,
                                      "Inverse Arnold transform did not perfectly restore the original square image.")

    def test_reversibility_nonsquare(self) -> None:
        """
        Tests if the transforms handle non-square images gracefully and maintain reversibility.
        The function should crop the image to the largest possible square.
        """
        # Create a 10x15 non-square image
        original_image = np.random.randint(0, 256, (10, 15), dtype=np.uint8)
        iterations = 5
        
        # The functions should operate on the largest inner square (10x10)
        cropped_original = original_image[:10, :10]

        # Apply the forward and inverse transforms
        scrambled = arnold.arnold_transform(original_image, iterations)
        unscrambled = arnold.inverse_arnold_transform(scrambled, iterations)

        # The result should be identical to the cropped original
        self.assertEqual(scrambled.shape, (10, 10), "Scrambled image should be square.")
        self.assertEqual(unscrambled.shape, (10, 10), "Unscrambled image should be square.")
        np.testing.assert_array_equal(cropped_original, unscrambled,
                                      "Inverse Arnold transform did not perfectly restore the cropped non-square image.")

    def test_identity_zero_iterations(self) -> None:
        """
        Tests if applying the transform with zero iterations returns the original image.
        """
        original_image = np.random.randint(0, 256, (10, 10), dtype=np.uint8)
        
        # Apply transform with 0 iterations
        scrambled = arnold.arnold_transform(original_image, 0)
        
        np.testing.assert_array_equal(original_image, scrambled,
                                      "Arnold transform with 0 iterations should not change the image.")

if __name__ == '__main__':
    unittest.main()
