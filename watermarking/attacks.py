# watermarking/attacks.py
import numpy as np
from skimage.util import random_noise
from skimage import transform
from PIL import Image
import io

def add_gaussian_noise(image, sigma=0.05):
    """
    Adds Gaussian noise to the image.
    
    Args:
        image (np.ndarray): The input image (expects float64 0-255).
        sigma (float): The standard deviation of the noise.
    
    Returns:
        np.ndarray: The attacked image.
    """
    # random_noise works on images scaled 0-1, so we scale, apply, then scale back
    img_0_1 = image / 255.0
    noisy_img_0_1 = random_noise(img_0_1, mode='gaussian', var=sigma**2)
    noisy_img_255 = (noisy_img_0_1 * 255.0).astype(image.dtype)
    return noisy_img_255

def apply_rotation(image, angle=5):
    """
    Rotates the image and then crops it back to the original size.
    
    Args:
        image (np.ndarray): The input image.
        angle (float): The rotation angle in degrees.
        
    Returns:
        np.ndarray: The attacked image.
    """
    # Rotate the image, preserving the original range
    rotated_image = transform.rotate(image, angle, resize=False, preserve_range=True, mode='constant', cval=0)
    return rotated_image.astype(image.dtype)

def apply_cropping(image, crop_fraction=0.25):
    """
    Crops the image by setting a central square to black.
    
    Args:
        image (np.ndarray): The input image.
        crop_fraction (float): The fraction of the image to crop from the center.
        
    Returns:
        np.ndarray: The attacked image.
    """
    attacked_image = image.copy()
    h, w = image.shape
    
    ch, cw = int(h * crop_fraction), int(w * crop_fraction)
    
    # Calculate start and end points for the central crop
    start_h = h // 2 - ch // 2
    end_h = start_h + ch
    start_w = w // 2 - cw // 2
    end_w = start_w + cw
    
    # Set the central area to 0 (black)
    attacked_image[start_h:end_h, start_w:end_w] = 0
    return attacked_image

def apply_jpeg_compression(image, quality=50):
    """
    Applies JPEG compression to the image.
    
    Args:
        image (np.ndarray): The input image (expects float64 0-255).
        quality (int): The JPEG quality setting (1-100).
        
    Returns:
        np.ndarray: The attacked image.
    """
    # Convert float64 (0-255) to uint8 (0-255) for Pillow
    pil_image = Image.fromarray(image.astype(np.uint8))
    
    # Save to a memory buffer
    buffer = io.BytesIO()
    pil_image.save(buffer, format='JPEG', quality=quality)
    
    # Read back from the buffer
    buffer.seek(0)
    jpeg_image_pil = Image.open(buffer)
    
    # Convert back to numpy array and original float dtype
    jpeg_image_np = np.array(jpeg_image_pil).astype(image.dtype)
    
    return jpeg_image_np
