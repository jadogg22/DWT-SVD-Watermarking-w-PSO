# watermarking/arnold.py
import numpy as np

# This script implements the Arnold Cat Map and its inverse transform.
# The Arnold Cat Map is a chaotic mapping used here to scramble the watermark image.
# This scrambling increases the security of the watermark by making it unrecognizable
# if intercepted and more robust to certain attacks like cropping, as the
# watermark's information is distributed across the entire image.
# Reference: https://en.wikipedia.org/wiki/Arnold%27s_cat_map

def arnold_transform(img: np.ndarray, iterations: int) -> np.ndarray:
    """
    Applies the Arnold Cat Map to a square image to scramble its pixels.

    The transformation is applied a specified number of times. If the input image
    is not square, it is cropped to the largest possible square from the top-left.

    Args:
        img (np.ndarray): The input image to be scrambled. It is expected to be a 2D numpy array.
        iterations (int): The number of times to apply the Arnold transformation.

    Returns:
        np.ndarray: The scrambled image as a 2D numpy array.
    """
    # The Arnold transform is defined for square images.
    # If the image is not square, crop it to the largest square from the top-left corner.
    if img.shape[0] != img.shape[1]:
        N = min(img.shape)
        img = img[:N, :N]
    
    N = img.shape[0]
    scrambled_img = img.copy()
    
    for _ in range(iterations):
        temp_img = np.zeros_like(scrambled_img)
        for i in range(N):
            for j in range(N):
                # The Arnold Cat Map transformation equations:
                # new_i = (i + j) mod N
                # new_j = (i + 2j) mod N
                new_i = (i + j) % N
                new_j = (i + 2 * j) % N
                temp_img[new_i, new_j] = scrambled_img[i, j]
        scrambled_img = temp_img
    
    return scrambled_img

def inverse_arnold_transform(img: np.ndarray, iterations: int) -> np.ndarray:
    """
    Applies the inverse Arnold Cat Map to a square image to unscramble it.

    The inverse transformation is applied a specified number of times, which must
    match the number of iterations used for the forward transform.

    Args:
        img (np.ndarray): The scrambled input image. It is expected to be a 2D numpy array.
        iterations (int): The number of times the inverse transformation is applied. This should
                          match the number of iterations used in the forward transform.

    Returns:
        np.ndarray: The original, unscrambled image as a 2D numpy array.
    """
    # The inverse transform also operates on square images.
    if img.shape[0] != img.shape[1]:
        N = min(img.shape)
        img = img[:N, :N]

    N = img.shape[0]
    unscrambled_img = img.copy()
    
    for _ in range(iterations):
        temp_img = np.zeros_like(unscrambled_img)
        for i in range(N):
            for j in range(N):
                # The inverse Arnold Cat Map transformation equations:
                # new_i = (2i - j) mod N
                # new_j = (-i + j) mod N
                new_i = (2 * i - j) % N
                new_j = (-i + j) % N
                temp_img[new_i, new_j] = unscrambled_img[i, j]
        unscrambled_img = temp_img
        
    return unscrambled_img
