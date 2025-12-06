# main.py
#
# Here is the commnet portion of the assignment the goes over the two things i've implmemented...
#
# 1.  DWT-SVD Watermarking:
#   - THis is my main method for hiding the secrets inside images.
#   - first we break down the image into different frequency parts using DWT (Discrete Wavelet Transform).
#   - Then, we mess with the "singular values" of one of these parts
#     (HL band) using SVD (Singular Value Decomposition) to embed our watermark.
#   - this is non blind watermarking, meaning we need the original image to get the watermark back.

# 2.  Particle Swarm Optimization (PSO) for finding the best 'alpha':
#     - This is where we get smart! We need to find the perfect "strength" (`alpha`) to embed the watermark – strong enough to survive attacks, but not so strong that you can see it.
#     - Instead of the super complicated method (MOGA) from the paper, we're using PSO. 
#     - PSO helps us balance two things: making the watermark invisible (good PSNR) and making it tough to remove (low Hamming Distance after attacks).
# It finds the best `alpha` by trying out different values and learning from what works best.
#
# So, in short: DWT-SVD hides the data, and PSO helps us find the best way to hide it.
#
import numpy as np
from skimage import data, transform, io
import os
import glob
import time

from watermarking import arnold, dwt_svd, metrics, pso, visualization



def process_image(img_path, watermark_orig, scrambled_wm, constants, output_dir):
    """
    Runs the complete watermarking pipeline for a single image.

    there are 4 main steps:
    1. Load and prepare the host image.
    2. Run PSO to find the optimal alpha for watermark embedding.
    3. Perform watermarking (embedding and extraction) using DWT-SVD.
    4. Evaluate the results and save visualizations.

    Parameters:
    - img_path: Path to the host image.
    - watermark_orig: Original watermark image.
    - scrambled_wm: Scrambled watermark image using Arnold Transform.
    - constants: Dictionary of constants and parameters for watermarking.
    - output_dir: Directory to save output visualizations.
    """
    print(f"\n--- Processing: {os.path.basename(img_path)} ---")
    start_time = time.time()

    # --- 1. Load and Prepare Image ---
    try:
        host_image_orig = io.imread(img_path, as_gray=True)
    except Exception as e:
        print(f"Error loading image {img_path}: {e}")
        return

    # Preprocess host image to a standard size
    host_image = transform.resize(host_image_orig, (512, 512), anti_aliasing=True)
    host_image = (host_image * constants['max_intensity']).astype(np.float64)

    # --- 2. Run PSO to Find Optimal Alpha ---
    best_alpha = pso.optimize_alpha(host_image, watermark_orig, scrambled_wm, constants)

    # --- 3. Perform Watermarking with the Best Alpha ---
    # Embed the watermark
    watermarked_image, keys = dwt_svd.embed_watermark(
        host_image, scrambled_wm, best_alpha, 
        wavelet=constants['dwt_wavelet'], level=constants['dwt_level']
    )
    watermarked_image_clipped = np.clip(watermarked_image, 0, constants['max_intensity'])
    
    # Extract the watermark
    extracted_scrambled = dwt_svd.extract_watermark(
        watermarked_image_clipped, keys, best_alpha, watermark_orig.shape,
        wavelet=constants['dwt_wavelet'], level=constants['dwt_level']
    )
    
    # Unscramble the extracted watermark
    extracted_final = arnold.inverse_arnold_transform(extracted_scrambled, iterations=constants['arnold_iterations'])
    
    # --- 4. Evaluate and Save Results ---
    final_metrics = metrics.calculate_metrics(
        watermark_orig, extracted_final, host_image, watermarked_image_clipped, 
        max_intensity_value=constants['max_intensity']
    )
    
    psnr_val, ncc_val, hd_val = final_metrics
    end_time = time.time()
    
    print(f"  - Optimal Alpha: {best_alpha:.4f}")
    print(f"  - PSNR: {psnr_val:.2f} dB")
    print(f"  - NCC: {ncc_val:.4f}")
    print(f"  - HD: {hd_val:.4f}")
    print(f"  - Time Taken: {end_time - start_time:.2f} seconds")
    
    # Visualize and save the results
    output_path = os.path.join(output_dir, f"result_{os.path.basename(img_path)}")
    visualization.show_images(
        host_image, watermarked_image_clipped, extracted_final, watermark_orig, final_metrics, best_alpha,
        output_path=output_path
    )
    print(f"  - Output saved to: {output_path}")

def main():
    """
    Main function to find all Kodak images and run the watermarking process on them.
    """
    # --- Configuration and Constants ---
    constants = {
        'dwt_wavelet': 'haar',
        'dwt_level': 1,
        'arnold_iterations': 5,
        'max_intensity': 255.0,
        # pso perameters. may come up with something more clever after we get the whole thing runnin.
        'w1': 0.7,  # Weight for imperceptibility (PSNR) 
        'w2': 0.3,  # Weight for robustness (HD)
    }
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    # --- Find all Kodak images ---
    image_paths = sorted(glob.glob('kodim*.png'))
    if not image_paths:
        print("No Kodak images (kodim*.png) found in the root directory.")
        return

    print(f"Found {len(image_paths)} images to process.")

    # --- Generate a single watermark to be used for all images ---
    print("Generating a single watermark for this batch run...")
    watermark_orig = np.random.randint(0, 2, (64, 64)).astype(np.float64)
    scrambled_wm = arnold.arnold_transform(watermark_orig, iterations=constants['arnold_iterations'])
    
    # --- Process each image ---
    for img_path in image_paths:
        process_image(img_path, watermark_orig, scrambled_wm, constants, output_dir)
        
    print("\nBatch processing complete.")

if __name__ == "__main__":
    main()