"""
This module provides functions for visualizing the results of the watermarking process.
It is designed to create a single, composite image that summarizes the outcome of one
watermarking scenario, making it easy to see the effects of embedding and any
subsequent attacks.
"""

import matplotlib.pyplot as plt
import numpy as np

def show_images(original: np.ndarray, watermarked: np.ndarray, extracted_watermark: np.ndarray, original_watermark: np.ndarray, metrics: tuple, best_alpha: float, output_path: str = None):
    """
    Generates and saves a 2x2 composite image showing the watermarking results.

    The plot includes the original host, the watermarked/attacked host, the
    original watermark, and the extracted watermark, along with key metrics displayed
    in the titles of the subplots.

    Args:
        original (np.ndarray): The original, unwatermarked host image.
        watermarked (np.ndarray): The watermarked (and possibly attacked) host image.
        extracted_watermark (np.ndarray): The final, binarized extracted watermark.
        original_watermark (np.ndarray): The original, ground-truth watermark.
        metrics (tuple): A tuple of performance metrics (psnr_val, ncc, hd).
        best_alpha (float): The optimal alpha value found by the PSO.
        output_path (str, optional): The file path to save the generated image.
                                     If None, the plot is displayed interactively.
    """
    if len(metrics) != 3:
        raise ValueError(f"Expected 3 metric values (psnr, ncc, hd), but got {len(metrics)}.")
    
    psnr_val, ncc, hd = metrics
    fig = plt.figure(figsize=(12, 10))
    
    # Set a main title for the entire figure, indicating the optimal alpha used.
    plt.suptitle(f"Optimal Alpha (PSO): {best_alpha:.4f}", fontsize=16)

    # Top-left: Original Host Image
    plt.subplot(2, 2, 1)
    plt.title('Original Host Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')
    
    # Top-right: Watermarked (or Attacked) Host Image
    # Display the imperceptibility metric (PSNR) here.
    plt.subplot(2, 2, 2)
    plt.title(f'Watermarked Image\nPSNR: {psnr_val:.2f} dB')
    plt.imshow(watermarked, cmap='gray')
    plt.axis('off')
    
    # Bottom-left: Original Watermark
    plt.subplot(2, 2, 3)
    plt.title('Original Watermark')
    plt.imshow(original_watermark, cmap='gray')
    plt.axis('off')

    # Bottom-right: Extracted Watermark
    # Display the robustness metrics (NCC and HD) here.
    plt.subplot(2, 2, 4)
    plt.title(f'Extracted Watermark\nNCC: {ncc:.4f}, HD: {hd:.4f}')
    plt.imshow(extracted_watermark, cmap='gray')
    plt.axis('off')
    
    # Adjust layout to prevent titles from overlapping.
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save the figure to a file or display it interactively.
    if output_path:
        plt.savefig(output_path)
        plt.close(fig) # Close the figure to free up memory.
    else:
        plt.show()
