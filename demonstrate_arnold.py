# demonstrate_arnold.py
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, transform, img_as_float
from skimage.color import rgb2gray
import os
import pywt

from watermarking import arnold

def prepare_logo(path, size=(64, 64)):
    """
    Loads a logo, converts it to a binary watermark, and resizes it.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Watermark image not found at path: {path}")
    
    # Load image, convert to grayscale
    logo_color = io.imread(path)
    
    # Check if the image has an alpha channel (RGBA) and remove it if present
    if logo_color.shape[2] == 4:
        logo_color = logo_color[:, :, :3] # Keep only RGB channels

    logo_gray = rgb2gray(logo_color)
    logo_resized = transform.resize(logo_gray, size, anti_aliasing=True)
    threshold = np.mean(logo_resized)
    logo_binary = (logo_resized > threshold).astype(np.float64)
    
    return logo_binary

def get_demo_modified_ll_band(host_image, watermark, alpha=40.0):
    """
    Performs a simple, direct addition of the watermark to the LL band.
    NOTE: This naive method is for DEMONSTRATION ONLY to visualize the impact.
    """
    # DWT on host
    coeffs = pywt.wavedec2(host_image, 'haar', level=1)
    LL, (HL, LH, HH) = coeffs
    
    # Directly add the watermark to the LL band
    # Ensure watermark is the same size as LL band
    if watermark.shape != LL.shape:
        watermark_resized = transform.resize(watermark, LL.shape, anti_aliasing=True)
    else:
        watermark_resized = watermark
        
    LL_prime = LL + alpha * watermark_resized
    
    return LL_prime

def main():
    """
    Generates a visualization to demonstrate the effect of the Arnold Transform.
    """
    print("--- Generating Enhanced Arnold Transform Demonstration (LL Band) ---")
    
    # --- 1. Setup ---
    LOGO_PATH = 'usu.png'
    HOST_IMAGE_PATH = 'kodim03.png'
    ARNOLD_ITERATIONS = 10
    OUTPUT_FILENAME = 'arnold_demonstration.png'
    
    # Prepare watermark
    try:
        watermark = prepare_logo(LOGO_PATH, size=(256, 256)) # Use a larger watermark for visibility
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
        
    # Prepare host image
    host_image = io.imread(HOST_IMAGE_PATH, as_gray=True)
    host_image = transform.resize(host_image, (512, 512), anti_aliasing=True)
    host_image = (host_image * 255.0).astype(np.float64)

    # Scramble the watermark
    scrambled_watermark = arnold.arnold_transform(watermark.copy(), ARNOLD_ITERATIONS)

    # --- 2. Get modified LL bands for visualization ---
    ll_unscrambled = get_demo_modified_ll_band(host_image, watermark)
    ll_scrambled = get_demo_modified_ll_band(host_image, scrambled_watermark)
    
    # Calculate global vmin/vmax for consistent LL band visualization
    all_ll_data = np.concatenate((ll_unscrambled.flatten(), ll_scrambled.flatten()))
    vmin_ll, vmax_ll = np.percentile(all_ll_data, [5, 95]) # Use 5th and 95th percentile for robust contrast

    # --- 3. Visualization ---
    fig, axes = plt.subplots(3, 2, figsize=(16, 24))
    fig.suptitle("The Value of Watermark Scrambling (Arnold Transform)", fontsize=20)

    # Row 1: The Watermarks
    axes[0, 0].imshow(watermark, cmap='gray')
    axes[0, 0].set_title('A: Original Structured Watermark (256x256)', fontsize=14)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(scrambled_watermark, cmap='gray')
    axes[0, 1].set_title('B: Watermark After Scrambling', fontsize=14)
    axes[0, 1].axis('off')
    
    # Row 2: Impact on Host Image's Frequency Domain (LL Band)
    axes[1, 0].imshow(ll_unscrambled, cmap='viridis', vmin=vmin_ll, vmax=vmax_ll)
    axes[1, 0].set_title('C: Host LL Band + Unscrambled WM', fontsize=14)
    axes[1, 0].text(0.5, -0.1, 'Clear ghosting of the logo is visible.\nThis heavily distorts the final image.', 
                    ha='center', transform=axes[1, 0].transAxes, fontsize=10)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(ll_scrambled, cmap='viridis', vmin=vmin_ll, vmax=vmax_ll)
    axes[1, 1].set_title('D: Host LL Band + Scrambled WM', fontsize=14)
    axes[1, 1].text(0.5, -0.1, 'Modifications are less structured,\nbut still impact the core image content.', 
                    ha='center', transform=axes[1, 1].transAxes, fontsize=10)
    axes[1, 1].axis('off')

    # Row 3: Explanation and Verification
    text_explanation = """Why Scramble? Comparing C to D:


1. Imperceptibility & Robustness:
   - Embedding a structured logo (C) creates
     obvious artifacts in the image's core data.
     This is bad for imperceptibility.
   - Scrambling (D) distributes the energy, making
     the distortion less structured, which is key
     for hiding it in the proper HL/LH bands."""
    axes[2, 0].text(0.5, 0.5, text_explanation, ha='center', va='center', fontsize=12, wrap=True, family='monospace')
    axes[2, 0].axis('off')

    unscrambled_watermark = arnold.inverse_arnold_transform(scrambled_watermark.copy(), ARNOLD_ITERATIONS)
    axes[2, 1].imshow(unscrambled_watermark, cmap='gray')
    axes[2, 1].set_title('Verification: Unscrambled Logo', fontsize=14)
    axes[2, 1].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(OUTPUT_FILENAME, dpi=300)
    
    print(f"Enhanced demonstration graphic saved to '{OUTPUT_FILENAME}'")

if __name__ == "__main__":
    main()
