"""
This module defines a suite of image processing attacks that can be applied to a
watermarked image to test the robustness of the watermark. Each function takes an
image as a numpy array and returns a modified, "attacked" version. These attacks
simulate real-world scenarios that a watermarked image might undergo, such as
compression, noise, and geometric distortions.
"""

import io
import numpy as np
from PIL import Image
from skimage import transform
from skimage.util import random_noise
from scipy.ndimage import gaussian_filter

def add_gaussian_noise(image: np.ndarray, sigma: float = 0.05) -> np.ndarray:
    """
    Simulates noise addition by adding Gaussian noise to the image.

    Args:
        image (np.ndarray): The input image, expected to be a float64 array with a range of [0, 255].
        sigma (float): The standard deviation of the Gaussian noise. A higher value
                       results in a more aggressive noise attack.

    Returns:
        np.ndarray: The attacked image with the same data type as the input.
    """
    # The scikit-image `random_noise` function is designed to work on images with a floating-point
    # representation in the range [0, 1]. To use it correctly, we first normalize the image,
    # then apply the noise, and finally scale it back to the original [0, 255] range.
    img_0_1 = image / 255.0
    noisy_img_0_1 = random_noise(img_0_1, mode='gaussian', var=sigma**2)
    noisy_img_255 = (noisy_img_0_1 * 255.0).astype(image.dtype)
    return noisy_img_255

def apply_rotation(image: np.ndarray, angle: float = 5) -> np.ndarray:
    """
    Simulates geometric distortion by rotating the image.

    The image is rotated by a specified angle, and the output image size is kept
    the same as the input. Areas outside the rotated image boundaries are filled with black.

    Args:
        image (np.ndarray): The input image.
        angle (float): The rotation angle in degrees.

    Returns:
        np.ndarray: The rotated image.
    """
    # `resize=False` is crucial to ensure the output image has the same dimensions as the input,
    # which is important for many watermarking schemes.
    # `preserve_range=True` prevents scikit-image from automatically rescaling the pixel values.
    rotated_image = transform.rotate(image, angle, resize=False, preserve_range=True, mode='constant', cval=0)
    return rotated_image.astype(image.dtype)

def apply_cropping(image: np.ndarray, crop_fraction: float = 0.25) -> np.ndarray:
    """
    Simulates data loss by cropping a random portion of the image.

    This attack sets a square portion of the image to black (0), effectively removing
    that part of the image data. The location of the crop is randomized to make the
    attack non-deterministic.

    Args:
        image (np.ndarray): The input image.
        crop_fraction (float): The fraction of the image's height and width to crop.

    Returns:
        np.ndarray: The cropped image.
    """
    attacked_image = image.copy()
    h, w = image.shape
    
    # Calculate the height and width of the block to remove.
    ch, cw = int(h * crop_fraction), int(w * crop_fraction)
    
    # Generate random start coordinates for the crop area.
    # This ensures that each call to the function is non-deterministic.
    if h - ch > 0:
        start_h = np.random.randint(0, h - ch)
    else:
        start_h = 0

    if w - cw > 0:
        start_w = np.random.randint(0, w - cw)
    else:
        start_w = 0

    end_h = start_h + ch
    end_w = start_w + cw
    
    # Set the randomly selected area to 0 (black).
    attacked_image[start_h:end_h, start_w:end_w] = 0
    return attacked_image

def apply_jpeg_compression(image: np.ndarray, quality: int = 50) -> np.ndarray:
    """
    Simulates a common lossy compression attack by applying JPEG compression.

    The image is saved as a JPEG in memory with a specified quality level and then reloaded,
    introducing compression artifacts.

    Args:
        image (np.ndarray): The input image, expected to be a float64 array with a range of [0, 255].
        quality (int): The JPEG quality setting, from 1 (lowest) to 100 (highest).

    Returns:
        np.ndarray: The image with JPEG compression artifacts.
    """
    # The Pillow library (PIL) is used for JPEG compression. It expects a uint8 image, so we convert.
    pil_image = Image.fromarray(image.astype(np.uint8))
    
    # Use an in-memory buffer to avoid writing to and from disk, which is more efficient.
    buffer = io.BytesIO()
    pil_image.save(buffer, format='JPEG', quality=quality)
    
    # Read the compressed image back from the buffer.
    buffer.seek(0)
    jpeg_image_pil = Image.open(buffer)
    
    # Convert back to a numpy array with the original float data type to maintain consistency.
    jpeg_image_np = np.array(jpeg_image_pil).astype(image.dtype)
    
    return jpeg_image_np

def apply_smoothing_filter(image: np.ndarray, sigma: int = 1) -> np.ndarray:
    """
    Applies a Gaussian filter to smooth the image.

    This is a linear filter that blurs the image, which can degrade or remove
    the high-frequency details where a watermark is often stored.

    Args:
        image (np.ndarray): The input image, expected to be a float64 array with a range of [0, 255].
        sigma (int): The standard deviation of the Gaussian kernel. A larger value
                     results in more blurring.

    Returns:
        np.ndarray: The filtered image.
    """
    # We use SciPy's gaussian_filter as it can operate directly on float arrays,
    # avoiding the precision loss of converting to uint8.
    filtered_image = gaussian_filter(image, sigma=sigma)
    return filtered_image.astype(image.dtype)

def apply_salt_pepper_noise(image: np.ndarray, amount: float = 0.05) -> np.ndarray:
    """
    Simulates data corruption by adding salt and pepper noise.

    This attack randomly replaces a fraction of pixels with either black (0) or white (255).

    Args:
        image (np.ndarray): The input image, expected to be a float64 array with a range of [0, 255].
        amount (float): The proportion of pixels to replace with noise (e.g., 0.05 for 5%).

    Returns:
        np.ndarray: The attacked image.
    """
    # Like Gaussian noise, 's&p' noise in scikit-image works on images scaled to [0, 1].
    img_0_1 = image / 255.0
    noisy_img_0_1 = random_noise(img_0_1, mode='s&p', amount=amount)
    noisy_img_255 = (noisy_img_0_1 * 255.0).astype(image.dtype)
    return noisy_img_255

def apply_resize(image: np.ndarray, target_size: tuple = (256, 256)) -> np.ndarray:
    """
    Resizes the image to a smaller target size and then resizes it back to its original size.
    This simulates interpolation attacks, which are common when images are resized on the web.

    Args:
        image (np.ndarray): The input image (expects float64 0-255).
        target_size (tuple): The intermediate size to resize the image to (height, width).

    Returns:
        np.ndarray: The attacked image after downscaling and upscaling.
    """
    original_shape = image.shape

    # Normalize to [0, 1] for skimage.transform.resize, which is the expected input range.
    img_0_1 = image / 255.0
    
    # Resize down to the target size. anti_aliasing is important to prevent artifacts.
    resized_down = transform.resize(img_0_1, target_size, anti_aliasing=True)
    
    # Resize back up to the original size.
    resized_up = transform.resize(resized_down, original_shape, anti_aliasing=True)
    
    # Scale back to the original [0, 255] range and ensure the original dtype.
    return (resized_up * 255.0).astype(image.dtype)
