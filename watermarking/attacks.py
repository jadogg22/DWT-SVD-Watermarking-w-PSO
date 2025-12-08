# watermarking/attacks.py
import numpy as np
from skimage.util import random_noise
from skimage import transform
from PIL import Image
import io
from skimage.filters import median
from skimage.morphology import disk

# This script defines a suite of image processing attacks that can be applied to
# a watermarked image to test the robustness of the watermark. Each function
# takes an image as input and returns a modified, "attacked" version.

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
    # The scikit-image `random_noise` function works on images scaled to [0, 1].
    # We normalize the image, apply noise, and then scale it back to the original [0, 255] range.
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
    # `resize=False` ensures the output image has the same dimensions as the input.
    # `preserve_range=True` prevents scikit-image from automatically rescaling the output.
    rotated_image = transform.rotate(image, angle, resize=False, preserve_range=True, mode='constant', cval=0)
    return rotated_image.astype(image.dtype)

def apply_cropping(image: np.ndarray, crop_fraction: float = 0.25) -> np.ndarray:
    """
    Simulates data loss by cropping the image.

    This attack sets a central square portion of the image to black (0),
    effectively removing that part of the image data.

    Args:
        image (np.ndarray): The input image.
        crop_fraction (float): The fraction of the image's height and width to crop from the center.
                               For example, 0.25 means 25% of the central area is removed.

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
    # The Pillow library (PIL) is used for JPEG compression and requires a uint8 image.
    pil_image = Image.fromarray(image.astype(np.uint8))
    
    # Use an in-memory buffer to avoid writing to disk.
    buffer = io.BytesIO()
    pil_image.save(buffer, format='JPEG', quality=quality)
    
    # Read the compressed image back from the buffer.
    buffer.seek(0)
    jpeg_image_pil = Image.open(buffer)
    
    # Convert back to a numpy array with the original float data type.
    jpeg_image_np = np.array(jpeg_image_pil).astype(image.dtype)
    
    return jpeg_image_np

def apply_median_filter(image: np.ndarray, disk_size: int = 3) -> np.ndarray:
    """
    Applies a median filter, a common non-linear noise reduction technique.

    This can smooth out the image and potentially remove the watermark data,
    which often resides in high-frequency areas.

    Args:
        image (np.ndarray): The input image, expected to be a float64 array with a range of [0, 255].
        disk_size (int): The radius of the disk-shaped structuring element used for the filter.

    Returns:
        np.ndarray: The filtered image.
    """
    # The scikit-image `median` filter expects a uint8 image.
    image_uint8 = image.astype(np.uint8)
    # The `disk` function creates a circular structuring element for the filter.
    filtered_image = median(image_uint8, disk(disk_size))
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
    # `random_noise` with mode='s&p' also works on images scaled to [0, 1].
    img_0_1 = image / 255.0
    noisy_img_0_1 = random_noise(img_0_1, mode='s&p', amount=amount)
    noisy_img_255 = (noisy_img_0_1 * 255.0).astype(image.dtype)
    return noisy_img_255

def apply_resize(image: np.ndarray, target_size: tuple = (256, 256)) -> np.ndarray:
    """
    Resizes the image to a smaller target size and then resizes it back to its original size.
    This simulates interpolation attacks.

    Args:
        image (np.ndarray): The input image (expects float64 0-255).
        target_size (tuple): The intermediate size to resize the image to (height, width).

    Returns:
        np.ndarray: The attacked image after downscaling and upscaling.
    """
    original_shape = image.shape

    # Normalize to [0, 1] for skimage.transform.resize
    img_0_1 = image / 255.0
    
    # Resize down
    resized_down = transform.resize(img_0_1, target_size, anti_aliasing=True)
    
    # Resize back up to original size
    resized_up = transform.resize(resized_down, original_shape, anti_aliasing=True)
    
    # Scale back to [0, 255] and ensure original dtype
    return (resized_up * 255.0).astype(image.dtype)
