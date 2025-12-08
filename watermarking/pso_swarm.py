"""
This module implements a Particle Swarm Optimization (PSO) algorithm to find the
optimal `alpha` (watermark strength) value. The goal of the optimization is to find an
`alpha` that provides the best possible trade-off between two competing objectives:

1.  **Robustness**: The ability of the watermark to survive various attacks.
2.  **Imperceptibility**: The visual quality of the watermarked image, which should be
    as close as possible to the original.

The PSO algorithm simulates a "swarm" of particles, where each particle represents a
potential `alpha` value. The particles "fly" through the search space, and their
movement is influenced by their own best known position and the best known position
of the entire swarm. This process iteratively converges on an optimal `alpha` value
that minimizes a cost function.

The cost function is a weighted sum of the watermark's robustness (measured by the
average Hamming Distance after attacks) and its imperceptibility (measured by PSNR).
"""

import numpy as np
import pyswarms as ps
import os
import json
import matplotlib.pyplot as plt
import logging
import cv2
from skimage.util import random_noise
from typing import Dict, Any, List
from . import dwt_svd, metrics, arnold

def _simulate_training_attacks(image: np.ndarray, max_intensity: float) -> List[np.ndarray]:
    """
    Applies a small, representative set of 'training' attacks to the image.

    During the PSO loop, applying the full suite of attacks at each step would be
    computationally expensive. Instead, we use a smaller set of key attacks that
    are representative of the broader suite. This provides a good estimate of
    robustness without slowing down the optimization process.

    This implementation is based on the attacks used in the reference paper, focusing
    on Gaussian noise and JPEG compression.

    Args:
        image (np.ndarray): The watermarked image to be attacked.
        max_intensity (float): The maximum possible pixel value of the image.

    Returns:
        List[np.ndarray]: A list of attacked images.
    """
    attacked_images = []
    
    # 1. Gaussian Noise (simulating sensor noise or transmission errors)
    # The variance is chosen to match the "mild" attacks in the reference paper.
    noisy = random_noise(image / max_intensity, mode='gaussian', var=0.005)
    noisy_scaled = (noisy * max_intensity).astype(np.float64)
    attacked_images.append(noisy_scaled)

    # 2. JPEG Compression (a very common real-world scenario)
    # A quality of 50 is a moderately aggressive compression level.
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50] 
    _, encimg = cv2.imencode('.jpg', image.astype(np.uint8), encode_param)
    jpeg_img = cv2.imdecode(encimg, 0).astype(np.float64)
    attacked_images.append(jpeg_img)
    
    return attacked_images

def _fitness_function(alphas: np.ndarray, host_img: np.ndarray, watermark_img: np.ndarray, scrambled_wm: np.ndarray, constants: Dict[str, Any]) -> np.ndarray:
    """
    The core fitness function for the PSO algorithm.

    This function calculates a "cost" for each `alpha` value provided by the PSO swarm.
    The cost is a weighted sum of imperceptibility (1 - normalized PSNR) and lack of
    robustness (average Hamming Distance). The PSO algorithm's goal is to minimize this cost.

    Args:
        alphas (np.ndarray): An array of `alpha` values, one for each particle in the swarm.
        host_img (np.ndarray): The original host image.
        watermark_img (np.ndarray): The original watermark image.
        scrambled_wm (np.ndarray): The scrambled version of the watermark.
        constants (Dict[str, Any]): A dictionary of constants, including DWT and Arnold settings.

    Returns:
        np.ndarray: An array of cost scores, one for each particle.
    """
    n_particles = alphas.shape[0]
    fitness_scores = np.zeros(n_particles)
    
    arnold_iters = constants['arnold']['iterations']
    dwt_w = constants['dwt']['wavelet']
    dwt_l = constants['dwt']['level']
    max_val = constants['max_intensity']
    
    # The weights determine the importance of imperceptibility vs. robustness.
    # Here, we give a slight edge to robustness, as a watermark that is not robust is useless.
    w_psnr = constants['pso']['w1']
    w_robust = constants['pso']['w2']

    for i in range(n_particles):
        alpha = alphas[i, 0]
        
        # --- Step 1: Embed the watermark with the current particle's alpha ---
        watermarked_image, keys = dwt_svd.embed_watermark(
            host_img, scrambled_wm, alpha, wavelet=dwt_w, level=dwt_l
        )
        watermarked_image = np.clip(watermarked_image, 0, max_val)
        
        # --- Step 2: Calculate Imperceptibility (PSNR) ---
        # A higher PSNR means better quality (less visible watermark).
        psnr_val = metrics.psnr(host_img, watermarked_image, data_range=max_val)
        
        # Normalize the PSNR. We cap it at 50dB because beyond this, improvements are
        # visually imperceptible, and we don't want the PSO to waste time on them.
        norm_psnr = min(psnr_val, 50.0) / 50.0

        # --- Step 3: Calculate Robustness (Average HD after attacks) ---
        attacked_versions = _simulate_training_attacks(watermarked_image, max_val)
        hd_sum = 0
        
        for att_img in attacked_versions:
            extracted_scrambled = dwt_svd.extract_watermark(
                att_img, keys, alpha, watermark_img.shape, wavelet=dwt_w, level=dwt_l
            )
            extracted_final = arnold.inverse_arnold_transform(extracted_scrambled, iterations=arnold_iters)
            
            # The calculate_metrics function returns (psnr, ncc, hd).
            _, _, hd_val = metrics.calculate_metrics(
                watermark_img, extracted_final, host_img, att_img, max_intensity_value=max_val
            )
            hd_sum += hd_val
            
        avg_hd = hd_sum / len(attacked_versions)
        
        # --- Step 4: Calculate the Final Cost ---
        # The goal is to MINIMIZE this cost.
        # Cost for imperceptibility: (1.0 - norm_psnr). A perfect PSNR (1.0) results in 0 cost.
        # Cost for robustness: avg_hd. A perfect HD (0.0) results in 0 cost.
        cost = (w_psnr * (1.0 - norm_psnr)) + (w_robust * avg_hd)
        
        fitness_scores[i] = cost
        
    return fitness_scores

def optimize_alpha(host_img: np.ndarray, watermark_img: np.ndarray, scrambled_wm: np.ndarray, constants: Dict[str, Any], image_filename_base: str, output_dir: str) -> float:
    """
    Runs the Particle Swarm Optimization to find the best alpha for a given image.

    This function initializes and runs the PSO optimizer, logs the results, and generates
    a convergence plot to visualize the optimization process.

    Args:
        host_img (np.ndarray): The original host image.
        watermark_img (np.ndarray): The original watermark image.
        scrambled_wm (np.ndarray): The scrambled watermark.
        constants (Dict[str, Any]): A dictionary of constants.
        image_filename_base (str): The base name of the image file, used for logging.
        output_dir (str): The directory to save logs and plots.

    Returns:
        float: The optimal alpha value found by the PSO.
    """
    logger = logging.getLogger("global")
    logger.info("Running PSO to find optimal alpha...")

    # PSO Options: c1, c2, and w are standard PSO parameters that control the
    # "cognitive," "social," and "inertia" components of the swarm's movement.
    options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
    
    # We define the search space for alpha. Based on empirical results, a range of
    # 0.1 to 10.0 is sufficient to find a good solution.
    bounds = (np.ones(1) * 0.1, np.ones(1) * 10.0)
    
    # Initialize the PSO optimizer.
    optimizer = ps.single.GlobalBestPSO(n_particles=12, dimensions=1, options=options, bounds=bounds)

    # Run the optimization loop.
    cost, pos = optimizer.optimize(
        lambda alphas: _fitness_function(alphas, host_img, watermark_img, scrambled_wm, constants),
        iters=20 
    )
    
    best_alpha = pos[0]
    logger.info(f"Optimization complete. Best alpha: {best_alpha:.4f}, Final cost: {cost:.4f}")

    # --- Fitness Trace Logging & Visualization ---
    # The following section reconstructs the optimization process to create a detailed
    # log and a convergence plot, which are valuable for analysis and reporting.
    pso_log_dir = os.path.join(output_dir, 'pso_logs')
    os.makedirs(pso_log_dir, exist_ok=True)
    
    trace = []
    logger.info("Reconstructing trace for visualization...")
    
    # Iterate through the optimizer's history to get the values at each iteration.
    for i, (cost_val, alpha_val) in enumerate(zip(optimizer.cost_history, optimizer.pos_history)):
        alpha_current = float(alpha_val[0])
        
        # We need to recalculate the individual PSNR and HD components to log them,
        # as the optimizer only stores the final combined cost.
        watermarked_image, keys = dwt_svd.embed_watermark(
            host_img, scrambled_wm, alpha_current, 
            wavelet=constants['dwt']['wavelet'], level=constants['dwt']['level']
        )
        watermarked_image = np.clip(watermarked_image, 0, constants['max_intensity'])
        
        psnr_clean = metrics.psnr(host_img, watermarked_image, data_range=constants['max_intensity'])

        attacked_versions = _simulate_training_attacks(watermarked_image, constants['max_intensity'])
        hd_sum = 0
        for att_img in attacked_versions:
            extracted_scrambled = dwt_svd.extract_watermark(
                att_img, keys, alpha_current, watermark_img.shape, 
                wavelet=constants['dwt']['wavelet'], level=constants['dwt']['level']
            )
            extracted_final = arnold.inverse_arnold_transform(
                extracted_scrambled, iterations=constants['arnold']['iterations']
            )
            _, _, hd_val = metrics.calculate_metrics(
                watermark_img, extracted_final, host_img, att_img, 
                max_intensity_value=constants['max_intensity']
            )
            hd_sum += hd_val
        avg_hd_robust = hd_sum / len(attacked_versions)

        trace.append({
            'iteration': i + 1,
            'best_alpha': alpha_current,
            'cost': cost_val,
            'psnr': psnr_clean,
            'hd': avg_hd_robust
        })

    # Save the detailed trace to a JSON file.
    trace_path = os.path.join(pso_log_dir, f"{image_filename_base.replace('.png', '')}_pso_trace.json")
    with open(trace_path, 'w') as f:
        json.dump(trace, f, indent=4)
    logger.info(f"PSO trace saved to {trace_path}")

    # Generate and save a convergence plot.
    fig, ax1 = plt.subplots()
    iterations = [t['iteration'] for t in trace]
    costs = [t['cost'] for t in trace]
    psnrs = [t['psnr'] for t in trace]
    hds = [t['hd'] for t in trace]

    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Fitness (Cost)', color='tab:blue')
    ax1.plot(iterations, costs, color='tab:blue', label='Fitness Cost')
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    ax2 = ax1.twinx()
    ax2.set_ylabel('PSNR (dB) / Avg HD', color='tab:red')
    ax2.plot(iterations, psnrs, color='tab:green', linestyle='--', label='PSNR (Clean)')
    ax2.plot(iterations, hds, color='tab:orange', linestyle='--', label='HD (Robust)')
    ax2.tick_params(axis='y', labelcolor='tab:red')

    fig.tight_layout()
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3)
    
    plot_path = os.path.join(pso_log_dir, f"{image_filename_base.replace('.png', '')}_convergence.png")
    plt.savefig(plot_path)
    plt.close(fig)
    logger.info(f"Convergence plot saved to {plot_path}")

    return best_alpha
