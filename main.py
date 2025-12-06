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

from watermarking import arnold, dwt_svd, metrics, pso, visualization, attacks



def _evaluate_and_log_results(watermark_orig, extracted_final, host_image, watermarked_image_clipped, constants, best_alpha, image_filename, attack_name, output_dir):
    """Helper to calculate, log, and visualize metrics."""
    final_metrics = metrics.calculate_metrics(
        watermark_orig, extracted_final, host_image, watermarked_image_clipped,
        max_intensity_value=constants['max_intensity']
    )
    psnr_val, ncc_val, hd_val = final_metrics

    print(f"    - {attack_name} -> PSNR: {psnr_val:.2f} dB, NCC: {ncc_val:.4f}, HD: {hd_val:.4f}")

    # Visualize and save the results
    output_path = os.path.join(output_dir, f"result_{os.path.basename(image_filename).replace('.png', '')}_{attack_name}.png")
    visualization.show_images(
        host_image, watermarked_image_clipped, extracted_final, watermark_orig, final_metrics, best_alpha,
        output_path=output_path
    )
    return {"psnr": psnr_val, "ncc": ncc_val, "hd": hd_val}


def process_image(img_path, watermark_orig, scrambled_wm, constants, output_dir, attacks_to_apply):
    """
    Runs the complete watermarking pipeline for a single image, including attacks.

    Parameters:
    - img_path: Path to the host image.
    - watermark_orig: Original watermark image.
    - scrambled_wm: Scrambled watermark image using Arnold Transform.
    - constants: Dictionary of constants and parameters for watermarking.
    - output_dir: Directory to save output visualizations.
    - attacks_to_apply: Dictionary of attack functions and their parameters.
    Returns:
    - all_results: Dictionary containing metrics for no-attack and all applied attacks.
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

    # Preprocess host image to a standard size
    host_image = transform.resize(host_image_orig, (512, 512), anti_aliasing=True)
    host_image = (host_image * constants['max_intensity']).astype(np.float64)

    # --- 2. Run PSO to Find Optimal Alpha ---
    best_alpha = pso.optimize_alpha(host_image, watermark_orig, scrambled_wm, constants)

    # --- 3. Perform Watermarking with the Best Alpha ---
    watermarked_image, keys = dwt_svd.embed_watermark(
        host_image, scrambled_wm, best_alpha,
        wavelet=constants['dwt_wavelet'], level=constants['dwt_level']
    )
    watermarked_image_clipped = np.clip(watermarked_image, 0, constants['max_intensity'])

    all_results = {}

    # --- 4. Evaluate No-Attack Scenario ---
    print(f"  - Optimal Alpha: {best_alpha:.4f}")
    print("  - Evaluating No Attack:")
    extracted_scrambled_no_attack = dwt_svd.extract_watermark(
        watermarked_image_clipped, keys, best_alpha, watermark_orig.shape,
        wavelet=constants['dwt_wavelet'], level=constants['dwt_level']
    )
    extracted_final_no_attack = arnold.inverse_arnold_transform(extracted_scrambled_no_attack, iterations=constants['arnold_iterations'])
    no_attack_metrics = _evaluate_and_log_results(
        watermark_orig, extracted_final_no_attack, host_image, watermarked_image_clipped,
        constants, best_alpha, image_filename, "no_attack", output_dir
    )
    all_results["no_attack"] = no_attack_metrics

    # --- 5. Apply Attacks and Evaluate ---
    print("  - Applying Attacks:")
    for attack_name, (attack_func, params) in attacks_to_apply.items():
        print(f"    - Running {attack_name}...")
        attacked_image = attack_func(watermarked_image_clipped.copy(), **params)

        extracted_scrambled_attacked = dwt_svd.extract_watermark(
            attacked_image, keys, best_alpha, watermark_orig.shape,
            wavelet=constants['dwt_wavelet'], level=constants['dwt_level']
        )
        extracted_final_attacked = arnold.inverse_arnold_transform(extracted_scrambled_attacked, iterations=constants['arnold_iterations'])
        attack_metrics = _evaluate_and_log_results(
            watermark_orig, extracted_final_attacked, host_image, attacked_image,
            constants, best_alpha, image_filename, attack_name, output_dir
        )
        all_results[attack_name] = attack_metrics

    end_time = time.time()
    print(f"  - Total Time Taken for {image_filename}: {end_time - start_time:.2f} seconds")
    return all_results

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

    # --- Define Attacks ---
    attacks_to_apply = {
        "gaussian_noise_0.01": (attacks.add_gaussian_noise, {"sigma": 0.01}),
        "gaussian_noise_0.05": (attacks.add_gaussian_noise, {"sigma": 0.05}),
        "rotation_2": (attacks.apply_rotation, {"angle": 2}),
        "rotation_5": (attacks.apply_rotation, {"angle": 5}),
        "cropping_0.05": (attacks.apply_cropping, {"crop_fraction": 0.05}),
        "cropping_0.1": (attacks.apply_cropping, {"crop_fraction": 0.1}),
        "jpeg_50": (attacks.apply_jpeg_compression, {"quality": 50}),
        "jpeg_20": (attacks.apply_jpeg_compression, {"quality": 20}),
    }

    # --- Find all Kodak images ---
    image_paths = sorted(glob.glob('kodim*.png')) # Original line for all images
    if not image_paths:
        print("No Kodak images (kodim*.png) found in the root directory.")
        return

    print(f"Found {len(image_paths)} images to process.")

    # --- Generate a single watermark to be used for all images ---
    print("Generating a single watermark for this batch run...")
    watermark_orig = np.random.randint(0, 2, (64, 64)).astype(np.float64)
    scrambled_wm = arnold.arnold_transform(watermark_orig, iterations=constants['arnold_iterations'])
    
    all_image_results = {} # To store results from all images

    # --- Process each image ---
    for img_path in image_paths:
        image_results = process_image(img_path, watermark_orig, scrambled_wm, constants, output_dir, attacks_to_apply)
        all_image_results[os.path.basename(img_path)] = image_results
        
    print("\nBatch processing complete.")

    # --- Aggregate and Print Results Summary ---
    print("\n--- Summary of Results ---")
    headers = ["Image"] + ["{}_PSNR".format(a) for a in ["no_attack"] + list(attacks_to_apply.keys())] + \
              ["{}_NCC".format(a) for a in ["no_attack"] + list(attacks_to_apply.keys())] + \
              ["{}_HD".format(a) for a in ["no_attack"] + list(attacks_to_apply.keys())]
    
    # Simple console table for now
    print(f"{'Image':<15}", end="")
    for attack_name in ["no_attack"] + list(attacks_to_apply.keys()):
        print(f"{attack_name + '_PSNR':<15} {attack_name + '_NCC':<15} {attack_name + '_HD':<15}", end="")
    print()

    for img_name, results in all_image_results.items():
        print(f"{img_name:<15}", end="")
        for attack_name in ["no_attack"] + list(attacks_to_apply.keys()):
            metrics_data = results.get(attack_name, {})
            psnr_val = metrics_data.get("psnr", np.nan)
            ncc_val = metrics_data.get("ncc", np.nan)
            hd_val = metrics_data.get("hd", np.nan)
            print(f"{psnr_val:<15.2f} {ncc_val:<15.4f} {hd_val:<15.4f}", end="")
        print()

if __name__ == "__main__":
    main()