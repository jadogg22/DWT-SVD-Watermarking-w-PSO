# watermarking/pso.py
import numpy as np
import pyswarms as ps
from . import dwt_svd
from . import metrics
from . import arnold

def _fitness_function(alphas, host_img, watermark_img, scrambled_wm, constants):
    """
    Private fitness function for PSO, designed to be called by the optimizer.
    We want to maximize PSNR and minimize Hamming Distance (HD).
    The fitness score is a weighted sum. Higher is better.
    `pyswarms` minimizes the return value, so we return a negative score.
    """
    n_particles = alphas.shape[0]
    fitness_scores = np.zeros(n_particles)
    
    # Unpack constants
    arnold_iterations = constants['arnold_iterations']
    dwt_wavelet = constants['dwt_wavelet']
    dwt_level = constants['dwt_level']
    max_intensity = constants['max_intensity']
    w1 = constants['w1'] # Weight for imperceptibility
    w2 = constants['w2'] # Weight for robustness

    for i in range(n_particles):
        alpha = alphas[i, 0]
        
        # Embed
        watermarked_image, keys = dwt_svd.embed_watermark(
            host_img, scrambled_wm, alpha, wavelet=dwt_wavelet, level=dwt_level
        )
        watermarked_image_clipped = np.clip(watermarked_image, 0, max_intensity)
        
        # Extract
        extracted_scrambled = dwt_svd.extract_watermark(
            watermarked_image_clipped, keys, alpha, watermark_img.shape, wavelet=dwt_wavelet, level=dwt_level
        )
        extracted_final = arnold.inverse_arnold_transform(extracted_scrambled, iterations=arnold_iterations)
        
        # Calculate metrics
        psnr_val, _, hd_val = metrics.calculate_metrics(
            watermark_img, extracted_final, host_img, watermarked_image_clipped, max_intensity_value=max_intensity
        )
        
        # Define the composite fitness score
        # We normalize PSNR to a 0-1 range (assuming max useful PSNR is ~60dB)
        # We use (1 - hd_val) to maximize robustness (since we want to minimize HD)
        normalized_psnr = min(psnr_val, 60.0) / 60.0
        
        # The fitness score to be maximized
        fitness = w1 * normalized_psnr + w2 * (1 - hd_val)
        fitness_scores[i] = fitness
        
    # Since pyswarms minimizes, we return the negative of our fitness score
    return -fitness_scores

def optimize_alpha(host_img, watermark_img, scrambled_wm, constants):
    """
    Initializes and runs the PSO to find the optimal alpha value.
    """
    print("Running Particle Swarm Optimization to find the best alpha...")

    # PSO options
    options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
    # Set bounds for alpha, e.g., from 0.1 to 10.0
    bounds = (np.ones(1) * 0.1, np.ones(1) * 10.0)
    
    # Initialize PSO
    optimizer = ps.single.GlobalBestPSO(
        n_particles=15, 
        dimensions=1, 
        options=options, 
        bounds=bounds
    )

    # Run the optimization
    # We use a lambda to pass the extra, static arguments to the fitness function
    cost, pos = optimizer.optimize(
        lambda alphas: _fitness_function(alphas, host_img, watermark_img, scrambled_wm, constants),
        iters=30  # Increase iterations for a more thorough search
    )
    
    best_alpha = pos[0]
    print(f"Optimization complete. Best alpha found: {best_alpha:.4f} with cost: {-cost:.4f}")
    
    return best_alpha
