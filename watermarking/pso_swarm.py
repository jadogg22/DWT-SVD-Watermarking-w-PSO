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
    Applies 'training' attacks to the image during the PSO loop.
    Matches the paper's key attacks: Noise and Compression.
    """
    attacked_images = []
    
    # 1. Gaussian Noise (Variance 0.005 to match paper's "mild" attacks)
    # The paper tests variances 0.005, 0.01 etc.
    noisy = random_noise(image / max_intensity, mode='gaussian', var=0.005)
    noisy_scaled = (noisy * max_intensity).astype(np.float64)
    attacked_images.append(noisy_scaled)

    # 2. JPEG Compression (Quality 50)
    # The paper shows results for Quality 50, 75
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50] 
    _, encimg = cv2.imencode('.jpg', image.astype(np.uint8), encode_param)
    jpeg_img = cv2.imdecode(encimg, 0).astype(np.float64)
    attacked_images.append(jpeg_img)
    
    return attacked_images

def _simulate_training_attacks2(image: np.ndarray, max_intensity: float) -> List[np.ndarray]:
    """
    Applies 'training' attacks to the image during the PSO loop.
    Added Median Filter to force the PSO to be more aggressive.
    """
    attacked_images = []
    
    # 1. Gaussian Noise (Standard Robustness)
    noisy = random_noise(image / max_intensity, mode='gaussian', var=0.005)
    noisy_scaled = (noisy * max_intensity).astype(np.float64)
    attacked_images.append(noisy_scaled)

    # 2. JPEG Compression (Standard Compression)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50] 
    _, encimg = cv2.imencode('.jpg', image.astype(np.uint8), encode_param)
    jpeg_img = cv2.imdecode(encimg, 0).astype(np.float64)
    attacked_images.append(jpeg_img)

    # 3. NEW: Median Filter (The "Hard" Attack)
    # This forces the alpha higher because median filters kill detail.
    from skimage.filters import median
    from skimage.morphology import disk
    # Use a small disk (radius 1 = 3x3) to simulate mild filtering
    med_img = median(image.astype(np.uint8), disk(1)).astype(np.float64)
    attacked_images.append(med_img)
    
    return attacked_images

def _fitness_function(alphas: np.ndarray, host_img: np.ndarray, watermark_img: np.ndarray, scrambled_wm: np.ndarray, constants: Dict[str, Any]) -> np.ndarray:
    n_particles = alphas.shape[0]
    cost_scores = np.zeros(n_particles)
    
    arnold_iters = constants['arnold']['iterations']
    dwt_w = constants['dwt']['wavelet']
    dwt_l = constants['dwt']['level']
    max_val = constants['max_intensity']
    
    # Paper uses Equal Weights (0.5/0.5)
    # We use slight bias towards Robustness because PSO is aggressive
    w_psnr = 0.4 
    w_robust = 0.6 

    for i in range(n_particles):
        alpha = alphas[i, 0]
        
        # --- 1. Embed ---
        watermarked_image, keys = dwt_svd.embed_watermark(
            host_img, scrambled_wm, alpha, wavelet=dwt_w, level=dwt_l
        )
        watermarked_image = np.clip(watermarked_image, 0, max_val)
        
        # --- 2. Calculate Imperceptibility (PSNR) ---
        # Paper Eq 12: PSNR = 10 * log10(255^2 / MSE)
        psnr_val = metrics.psnr(host_img, watermarked_image, data_range=max_val)
        
        # Normalize PSNR: Paper achieves ~50-60dB. 
        # We cap "perfection" at 50dB to prevent PSO from obsessing over invisible gains.
        norm_psnr = min(psnr_val, 50.0) / 50.0

        # --- 3. Calculate Robustness (Simulated Attacks) ---
        attacked_versions = _simulate_training_attacks(watermarked_image, max_val)
        hd_sum = 0
        
        for att_img in attacked_versions:
            extracted_scrambled = dwt_svd.extract_watermark(
                att_img, keys, alpha, watermark_img.shape, wavelet=dwt_w, level=dwt_l
            )
            extracted_final = arnold.inverse_arnold_transform(extracted_scrambled, iterations=arnold_iters)
            
            # Use HD (Hamming Distance) for the cost function
            # metrics.calculate_metrics returns: psnr, ncc, hd
            _, _, hd_val = metrics.calculate_metrics(
                watermark_img, extracted_final, host_img, att_img, max_intensity_value=max_val
            )
            hd_sum += hd_val
            
        avg_hd = hd_sum / len(attacked_versions)
        
        # --- 4. Cost Function (Minimization) ---
        # PSO Objective: Minimize (w1*(1-PSNR_norm) + w2*HD)
        cost = (w_psnr * (1.0 - norm_psnr)) + (w_robust * avg_hd)
        
        cost_scores[i] = cost
        
    return cost_scores

def optimize_alpha(host_img: np.ndarray, watermark_img: np.ndarray, scrambled_wm: np.ndarray, constants: Dict[str, Any], image_filename_base: str, output_dir: str) -> float:
    logger = logging.getLogger("global")
    logger.info("Running Robust PSO (Training against Noise/JPEG)...")

    # PSO Options
    options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
    
    # Paper tests alphas 0.1 - 0.5 for multi-band. 
    # Since we are optimizing, we allow a wider range (0.1 to 10.0) to be safe.
    bounds = (np.ones(1) * 0.1, np.ones(1) * 10.0)
    
    optimizer = ps.single.GlobalBestPSO(n_particles=12, dimensions=1, options=options, bounds=bounds)

    cost, pos = optimizer.optimize(
        lambda alphas: _fitness_function(alphas, host_img, watermark_img, scrambled_wm, constants),
        iters=20 
    )
    
    best_alpha = pos[0]
    logger.info(f"Optimization complete. Best alpha: {best_alpha:.4f} Cost: {cost:.4f}")

    # --- Fitness Trace Logging & Visualization ---
    pso_log_dir = os.path.join(output_dir, 'pso_logs')
    os.makedirs(pso_log_dir, exist_ok=True)
    
    trace = []
    logger.info("Reconstructing trace for visualization...")
    
    # We iterate through history to rebuild the graph points
    for i, (cost_val, alpha_val) in enumerate(zip(optimizer.cost_history, optimizer.pos_history)):
        alpha_current = float(alpha_val[0])
        
        # 1. Embed with current alpha
        watermarked_image, keys = dwt_svd.embed_watermark(
            host_img, scrambled_wm, alpha_current, 
            wavelet=constants['dwt']['wavelet'], level=constants['dwt']['level']
        )
        watermarked_image = np.clip(watermarked_image, 0, constants['max_intensity'])
        
        # 2. Get CLEAN PSNR (for the graph)
        psnr_clean = metrics.psnr(host_img, watermarked_image, data_range=constants['max_intensity'])

        # 3. Get ROBUST HD (Average of attacks, for the graph)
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
            'hd': avg_hd_robust # This is now the ROBUST HD, not the cheating "0.0"
        })

    # Save trace to JSON
    trace_path = os.path.join(pso_log_dir, f"{image_filename_base.replace('.png', '')}_pso_trace.json")
    with open(trace_path, 'w') as f:
        json.dump(trace, f, indent=4)
    logger.info(f"PSO trace saved to {trace_path}")

    # Generate and save convergence plot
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
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3)
    
    plot_path = os.path.join(pso_log_dir, f"{image_filename_base.replace('.png', '')}_convergence.png")
    plt.savefig(plot_path)
    plt.close(fig)
    logger.info(f"Convergence plot saved to {plot_path}")

    return best_alpha
