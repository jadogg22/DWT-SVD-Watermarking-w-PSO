# watermarking/arnold.py
import numpy as np

#https://en.wikipedia.org/wiki/Arnold%27s_cat_map

def arnold_transform(img, iterations):
    """
    Applies the Arnold Map to scramble the watermark image.
    """
    if img.shape[0] != img.shape[1]:
        N = min(img.shape)
        img = img[:N, :N]
    
    N = img.shape[0]
    scrambled_img = img.copy()
    
    for _ in range(iterations):
        temp_img = np.zeros_like(scrambled_img)
        for i in range(N):
            for j in range(N):
                new_i = (i + j) % N
                new_j = (i + 2 * j) % N
                temp_img[new_i, new_j] = scrambled_img[i, j]
        scrambled_img = temp_img
    
    return scrambled_img

def inverse_arnold_transform(img, iterations):
    """
    Applies the inverse Arnold Map to unscramble the watermark.
    """
    if img.shape[0] != img.shape[1]:
        N = min(img.shape)
        img = img[:N, :N]

    N = img.shape[0]
    unscrambled_img = img.copy()
    
    for _ in range(iterations):
        temp_img = np.zeros_like(unscrambled_img)
        for i in range(N):
            for j in range(N):
                new_i = (2 * i - j) % N
                new_j = (-i + j) % N
                temp_img[new_i, new_j] = unscrambled_img[i, j]
        unscrambled_img = temp_img
        
    return unscrambled_img
