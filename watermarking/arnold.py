# watermarking/arnold.py
import numpy as np

# This script uses the Arnold Cat Map to scramble (and unscramble!) watermark images.
# Think of it as mixing up the pixels like a deck of cards. This makes the watermark
# super hard to recognize if someone tries to steal it, and helps it survive attacks
# since its info is spread out everywhere.
# Fun fact: it's a "chaotic map" – like a digital blender for images!
# Reference: https://en.wikipedia.org/wiki/Arnold%27s_cat_map

def arnold_transform(img: np.ndarray, iterations: int) -> np.ndarray:
    """
    Scrambles an image using the Arnold Cat Map. This version is super fast
    because it uses clever NumPy tricks instead of slow loops.

    We'll apply this scramble a set number of times. If your image isn't perfectly
    square, we'll just use the biggest square part from the top-left corner.

    Args:
        img (np.ndarray): The image you want to scramble (should be a 2D array).
        iterations (int): How many times to mix up the image.

    Returns:
        np.ndarray: Your scrambled image.
    """
    if img.shape[0] != img.shape[1]:
        N = min(img.shape)
        img = img[:N, :N]
    
    N = img.shape[0]
    # Set up a grid for all the pixel locations.
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')

    scrambled_img = img.copy()
    for _ in range(iterations):
        # Apply the Arnold Cat Map math to figure out new spots for all pixels.
        new_i = (i + j) % N
        new_j = (i + 2 * j) % N
        # Move all the pixels to their new spots at once – way faster than one by one!
        scrambled_img = scrambled_img[new_i, new_j]
    
    return scrambled_img

def inverse_arnold_transform(img: np.ndarray, iterations: int) -> np.ndarray:
    """
    Unscrambles an image that was mixed up by the Arnold Cat Map. This is also
    super fast thanks to NumPy!

    You need to apply this the exact same number of times you scrambled it.

    Args:
        img (np.ndarray): Your scrambled image (should be a 2D array).
        iterations (int): How many times to undo the scramble. This *must* match
                          the number of times it was scrambled!

    Returns:
        np.ndarray: Your original, unscrambled image.
    """
    if img.shape[0] != img.shape[1]:
        N = min(img.shape)
        img = img[:N, :N]

    N = img.shape[0]
    # Set up a grid for all the pixel locations.
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')

    unscrambled_img = img.copy()
    for _ in range(iterations):
        # Apply the *inverse* Arnold Cat Map math to put pixels back in place.
        new_i = (2 * i - j) % N
        new_j = (-i + j) % N
        # Move all the pixels to their original spots at once!
        unscrambled_img = unscrambled_img[new_i, new_j]
        
    return unscrambled_img
