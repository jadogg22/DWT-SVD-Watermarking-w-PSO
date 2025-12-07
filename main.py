# main.py

# This script serves as the main entry point for the DWT-SVD watermarking project.
# It orchestrates the entire pipeline, from loading data to running the optimization,
# embedding the watermark, evaluating its robustness against various attacks,
# and saving the results.

# Key Improvements & Changes vs. Original Paper:
# 1.  Optimization Algorithm: This implementation uses Particle Swarm Optimization (PSO)
#     to find the optimal embedding strength (alpha), replacing the Multi-Objective
#     Genetic Algorithm (MOGA) from the original paper. PSO is generally faster
#     and simpler to configure.
# 2.  Expanded Attack Suite: A wider range of common image processing attacks are
#     programmatically applied to test the watermark's robustness.
# 3.  Automated Pipeline: The entire process, from processing multiple images to
#     generating results and visualizations, is automated.

import numpy as np
from skimage import data, transform, io
import os
import glob
import time
import json

from watermarking import arnold, dwt_svd, metrics, pso, visualization, attacks

def _evaluate_and_log_results(watermark_orig, extracted_final, host_image, watermarked_image_clipped, constants, best_alpha, image_filename_base, attack_name, output_dir, attacked_image=None):
    """
    A helper function to centralize metric calculation, logging, and image saving.

    For a given scenario (e.g., a specific attack on a specific image), this function:
    1. Calculates all performance metrics (PSNR, NCC, HD, SSIM).
    2. Prints the results to the console.
    3. Saves the individual component images (host, watermarked, attacked, etc.)
       for use in generating final report visualizations.
    4. Saves a composite 2x2 visualization for quick manual review.

    Args:
        watermark_orig (np.ndarray): The ground-truth watermark.
        extracted_final (np.ndarray): The raw, un-binarized extracted watermark.
        host_image (np.ndarray): The original host image.
        watermarked_image_clipped (np.ndarray): The watermarked host image before attacks.
        constants (dict): Dictionary of global parameters.
        best_alpha (float): The optimal alpha found by PSO for this host image.
        image_filename_base (str): The base name of the host image file (e.g., 'kodim01.png').
        attack_name (str): The name of the attack scenario (e.g., 'jpeg_50').
        output_dir (str): The directory to save output images.
        attacked_image (np.ndarray, optional): The watermarked image after an attack has been applied.
                                               If None, it's assumed this is the 'no_attack' case.

    Returns:
        dict: A dictionary containing the calculated metric values.
    """
    # Calculate all four performance metrics.
    final_metrics = metrics.calculate_metrics(
        watermark_orig, extracted_final, host_image, watermarked_image_clipped,
        max_intensity_value=constants['max_intensity']
    )
    psnr_val, ncc_val, hd_val, ssim_val = final_metrics

    print(f"    - {attack_name} -> PSNR: {psnr_val:.2f} dB, NCC: {ncc_val:.4f}, HD: {hd_val:.4f}, SSIM: {ssim_val:.4f}")

    # Binarize the extracted watermark before saving to get a clean black/white image.
    extracted_final_binary = (extracted_final > np.mean(extracted_final)).astype(np.uint8)
    
    # --- Save individual images for report generation ---
    base_name = os.path.basename(image_filename_base).replace('.png', '')
    
    # Save original host and watermark only once.
    original_host_save_path = os.path.join(output_dir, f"host_{base_name}.png")
    if not os.path.exists(original_host_save_path):
        io.imsave(original_host_save_path, host_image.astype(np.uint8))

    original_wm_save_path = os.path.join(output_dir, f"watermark_orig_{base_name}.png")
    if not os.path.exists(original_wm_save_path):
        io.imsave(original_wm_save_path, (watermark_orig * constants['max_intensity']).astype(np.uint8))

    # Save the watermarked image (no attack)
    if attack_name == "no_attack":
        watermarked_save_path = os.path.join(output_dir, f"watermarked_{base_name}.png")
        io.imsave(watermarked_save_path, watermarked_image_clipped.astype(np.uint8))
        
    # Save the attacked version of the watermarked image.
    if attacked_image is not None:
        attacked_image_save_path = os.path.join(output_dir, f"attacked_{base_name}_{attack_name}.png")
        io.imsave(attacked_image_save_path, attacked_image.astype(np.uint8))

    # Save the final binarized extracted watermark.
    extracted_wm_save_path = os.path.join(output_dir, f"extracted_wm_{base_name}_{attack_name}.png")
    io.imsave(extracted_wm_save_path, (extracted_final_binary * constants['max_intensity']).astype(np.uint8))
    
    # Also save the 2x2 composite visualization for easy manual review.
    composite_output_path = os.path.join(output_dir, f"composite_result_{base_name}_{attack_name}.png")
    visualization.show_images(
        host_image, watermarked_image_clipped, extracted_final_binary, watermark_orig, final_metrics, best_alpha,
        output_path=composite_output_path
    )
    
    return {"psnr": psnr_val, "ncc": ncc_val, "hd": hd_val, "ssim": ssim_val}


def process_image(img_path, watermark_orig, scrambled_wm, constants, output_dir, attacks_to_apply):
    """
    Runs the full watermarking and evaluation pipeline for a single host image.

    Args:
        img_path (str): Path to the host image file.
        watermark_orig (np.ndarray): The original, ground-truth watermark.
        scrambled_wm (np.ndarray): The scrambled version of the watermark for embedding.
        constants (dict): Global parameters for the pipeline.
        output_dir (str): Directory to save all generated files.
        attacks_to_apply (dict): A dictionary defining the attacks to be evaluated.

    Returns:
        dict: A dictionary where keys are attack names and values are the corresponding
              metric results for the processed image.
    """
    image_filename = os.path.basename(img_path)
    print(f"\n--- Processing: {image_filename} ---")
    start_time = time.time()

    # --- 1. Load and Prepare Image ---
    try:
        host_image_orig = io.imread(img_path, as_gray=True)
    except Exception as e:
        print(f"Error loading image {img_path}: {e}")
        return {}

    # Standardize host image size and data type for consistency.
    host_image = transform.resize(host_image_orig, (512, 512), anti_aliasing=True)
    host_image = (host_image * constants['max_intensity']).astype(np.float64)

    # --- 2. Run PSO to Find Optimal Alpha ---
    # This is the core optimization step.
    best_alpha = pso.optimize_alpha(host_image, watermark_orig, scrambled_wm, constants)

    # --- 3. Perform Watermarking with the Best Alpha ---
    watermarked_image, keys = dwt_svd.embed_watermark(
        host_image, scrambled_wm, best_alpha,
        wavelet=constants['dwt_wavelet'], level=constants['dwt_level']
    )
    # Clip values to the valid [0, 255] range.
    watermarked_image_clipped = np.clip(watermarked_image, 0, constants['max_intensity'])

    all_results = {}

    # --- 4. Evaluate No-Attack Scenario ---
    # This provides a baseline for robustness metrics (should be near perfect)
    # and the primary measure of imperceptibility.
    print(f"  - Optimal Alpha: {best_alpha:.4f}")
    print("  - Evaluating No Attack:")
    extracted_scrambled_no_attack = dwt_svd.extract_watermark(
        watermarked_image_clipped, keys, best_alpha, watermark_orig.shape,
        wavelet=constants['dwt_wavelet'], level=constants['dwt_level']
    )
    extracted_final_no_attack = arnold.inverse_arnold_transform(extracted_scrambled_no_attack, iterations=constants['arnold_iterations'])
    no_attack_metrics = _evaluate_and_log_results(
        watermark_orig, extracted_final_no_attack, host_image, watermarked_image_clipped,
        constants, best_alpha, image_filename, "no_attack", output_dir,
        attacked_image=watermarked_image_clipped # For saving, the "attacked" image is the watermarked one.
    )
    all_results["no_attack"] = no_attack_metrics

    # --- 5. Apply Attacks and Evaluate Robustness ---
    print("  - Applying Attacks:")
    for attack_name, (attack_func, params) in attacks_to_apply.items():
        print(f"    - Running {attack_name}...")
        attacked_image = attack_func(watermarked_image_clipped.copy(), **params)

        # Extract the watermark from the *attacked* image.
        extracted_scrambled_attacked = dwt_svd.extract_watermark(
            attacked_image, keys, best_alpha, watermark_orig.shape,
            wavelet=constants['dwt_wavelet'], level=constants['dwt_level']
        )
        extracted_final_attacked = arnold.inverse_arnold_transform(extracted_scrambled_attacked, iterations=constants['arnold_iterations'])
        
        # Evaluate and log the results for this specific attack.
        attack_metrics = _evaluate_and_log_results(
            watermark_orig, extracted_final_attacked, host_image, attacked_image,
            constants, best_alpha, image_filename, attack_name, output_dir,
            attacked_image=attacked_image
        )
        all_results[attack_name] = attack_metrics

    end_time = time.time()
    print(f"  - Total Time Taken for {image_filename}: {end_time - start_time:.2f} seconds")
    return all_results

def save_results_to_json(results, filename="results.json"):
    """Saves the aggregated results dictionary to a JSON file for later analysis."""
    with open(filename, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {filename}")

def main():
    """
    Main execution function for the watermarking experiment.
    """
    # --- Configuration and Constants ---
    # This dictionary holds all the key parameters for the experiment.
    constants = {
        'dwt_wavelet': 'haar',      # Wavelet used for DWT. 'haar' is simple and fast.
        'dwt_level': 2,             # Number of DWT decomposition levels. (Changed from 1 to 2)
        'arnold_iterations': 5,     # Number of scrambling iterations for the watermark.
        'max_intensity': 255.0,     # Standard max intensity for 8-bit grayscale images.
        'w1': 0.7,                  # PSO fitness function weight for imperceptibility (PSNR).
        'w2': 0.3,                  # PSO fitness function weight for robustness (1 - HD).
    }
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    # --- Define Attack Suite ---
    # This dictionary defines all the attacks that will be tested. The keys are the
    # names of the attacks, and the values are tuples containing the attack
    # function and a dictionary of its parameters.
    attacks_to_apply = {
        "gaussian_noise_0.1": (attacks.add_gaussian_noise, {"sigma": 0.1}),
        "gaussian_noise_0.2": (attacks.add_gaussian_noise, {"sigma": 0.2}),
        "gaussian_noise_0.3": (attacks.add_gaussian_noise, {"sigma": 0.3}),
        "gaussian_noise_0.4": (attacks.add_gaussian_noise, {"sigma": 0.4}),
        "rotation_10": (attacks.apply_rotation, {"angle": 10}),
        "rotation_20": (attacks.apply_rotation, {"angle": 20}),
        "rotation_30": (attacks.apply_rotation, {"angle": 30}),
        "rotation_60": (attacks.apply_rotation, {"angle": 60}),
        "median_filter_3x3": (attacks.apply_median_filter, {"disk_size": 1}), # disk(1) creates 3x3 kernel
        "median_filter_5x5": (attacks.apply_median_filter, {"disk_size": 2}), # disk(2) creates 5x5 kernel
        "median_filter_7x7": (attacks.apply_median_filter, {"disk_size": 3}), # disk(3) creates 7x7 kernel
        "cropping_25px": (attacks.apply_cropping, {"crop_fraction": 25/512}),
        "cropping_50px": (attacks.apply_cropping, {"crop_fraction": 50/512}),
        "cropping_100px": (attacks.apply_cropping, {"crop_fraction": 100/512}),
        "jpeg_45": (attacks.apply_jpeg_compression, {"quality": 45}),
        "jpeg_50": (attacks.apply_jpeg_compression, {"quality": 50}),
        "jpeg_70": (attacks.apply_jpeg_compression, {"quality": 70}),
        "resize_256x256": (attacks.apply_resize, {"target_size": (256, 256)}),
        "resize_128x128": (attacks.apply_resize, {"target_size": (128, 128)}),
        "salt_pepper_0.01": (attacks.apply_salt_pepper_noise, {"amount": 0.01}),
        "salt_pepper_0.05": (attacks.apply_salt_pepper_noise, {"amount": 0.05}),
        "salt_pepper_0.1": (attacks.apply_salt_pepper_noise, {"amount": 0.1}),
    }

    # --- Load Image and Watermark Data ---
    # Find all Kodak test images in the root directory.
    image_paths = sorted(glob.glob('kodim*.png'))
    if not image_paths:
        print("No Kodak images (kodim*.png) found in the root directory.")
        return

    print(f"Found {len(image_paths)} images to process.")

    # Load the pre-processed binary logo to be used as the watermark.
    print("Loading logo watermark for this batch run...")
    try:
        watermark_orig_loaded = io.imread('logo_watermark.png', as_gray=True)
        # Resize to a standard 40x40 and ensure it's a binary float64 array. (Changed from 64x64 to 40x40)
        watermark_orig = transform.resize(watermark_orig_loaded, (40, 40), anti_aliasing=True)
        watermark_orig = (watermark_orig > np.mean(watermark_orig)).astype(np.float64)
    except FileNotFoundError:
        print("Error: logo_watermark.png not found. Please create it first.")
        return

    # Scramble the watermark for embedding.
    scrambled_wm = arnold.arnold_transform(watermark_orig, iterations=constants['arnold_iterations'])
    
    all_image_results = {} # Dictionary to aggregate results from all images.

    # --- Process Each Image ---
    for img_path in image_paths:
        image_results = process_image(img_path, watermark_orig, scrambled_wm, constants, output_dir, attacks_to_apply)
        all_image_results[os.path.basename(img_path)] = image_results
        
    print("\nBatch processing complete.")

    # --- Print Summary Table and Save Results ---
    print("\n--- Summary of Results ---")
    
    print(f"{'Image':<15}", end="")
    attack_keys = ["no_attack"] + list(attacks_to_apply.keys())
    for attack_name in attack_keys:
        print(f"{attack_name + '_PSNR':<15} {attack_name + '_NCC':<15} {attack_name + '_HD':<15} {attack_name + '_SSIM':<15}", end="")
    print()

    for img_name, results in all_image_results.items():
        print(f"{img_name:<15}", end="")
        for attack_name in attack_keys:
            metrics_data = results.get(attack_name, {})
            psnr_val = metrics_data.get("psnr", np.nan)
            ncc_val = metrics_data.get("ncc", np.nan)
            hd_val = metrics_data.get("hd", np.nan)
            ssim_val = metrics_data.get("ssim", np.nan)
            print(f"{psnr_val:<15.2f} {ncc_val:<15.4f} {hd_val:<15.4f} {ssim_val:<15.4f}", end="")
        print()

    save_results_to_json(all_image_results)

if __name__ == "__main__":
    main()