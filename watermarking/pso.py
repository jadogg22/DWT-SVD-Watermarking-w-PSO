# watermarking/pso.py
import numpy as np
import pyswarms as ps
from . import dwt_svd
from . import metrics
from . import arnold

# This script implements the Particle Swarm Optimization (PSO) to find the
# optimal embedding strength (`alpha`). This is the core "improvement" over the
# original paper's algorithm, which used a Multi-Objective Genetic Algorithm (MOGA).
# PSO is chosen for its relative simplicity and computational efficiency.

def _fitness_function(alphas, host_img, watermark_img, scrambled_wm, constants):
    """
    Private fitness function to be evaluated by the PSO optimizer.

    This function calculates a fitness score for each particle (each `alpha` value)
    in the swarm. The score is a composite of imperceptibility (PSNR) and
    robustness (Hamming Distance), representing the trade-off between the two.

    Args:
        alphas (np.ndarray): A numpy array of shape (n_particles, 1) where each
                             row is a candidate `alpha` value for a particle.
        host_img (np.ndarray): The original host image.
        watermark_img (np.ndarray): The original (unscrambled) watermark.
        scrambled_wm (np.ndarray): The scrambled watermark to be embedded.
        constants (dict): A dictionary of system parameters (e.g., weights, wavelet type).

    Returns:
        np.ndarray: An array of negative fitness scores of shape (n_particles,).
                    The scores are negated because `pyswarms` is a minimizer,
                    while our objective is to maximize fitness.
    """
    n_particles = alphas.shape[0]
    fitness_scores = np.zeros(n_particles)
    
    # Unpack constants for use in the loop
    arnold_iterations = constants['arnold_iterations']
    dwt_wavelet = constants['dwt_wavelet']
    dwt_level = constants['dwt_level']
    max_intensity = constants['max_intensity']
    w1 = constants['w1']  # Weight for imperceptibility (PSNR)
    w2 = constants['w2']  # Weight for robustness (HD)

    # Evaluate each particle (alpha value)
    for i in range(n_particles):
        alpha = alphas[i, 0]
        
        # 1. Embed the watermark with the current particle's alpha
        watermarked_image, keys = dwt_svd.embed_watermark(
            host_img, scrambled_wm, alpha, wavelet=dwt_wavelet, level=dwt_level
        )
        watermarked_image_clipped = np.clip(watermarked_image, 0, max_intensity)
        
        # 2. Extract the watermark to test robustness (no attack is applied here)
        extracted_scrambled = dwt_svd.extract_watermark(
            watermarked_image_clipped, keys, alpha, watermark_img.shape, wavelet=dwt_wavelet, level=dwt_level
        )
        extracted_final = arnold.inverse_arnold_transform(extracted_scrambled, iterations=arnold_iterations)
        
        # 3. Calculate performance metrics
        psnr_val, _, hd_val, _ = metrics.calculate_metrics(
            watermark_img, extracted_final, host_img, watermarked_image_clipped, max_intensity_value=max_intensity
        )
        
        # 4. Define the composite fitness score
        # The goal is to maximize this score.
        # PSNR is normalized to a [0, 1] range. We cap it at 60dB, as values beyond
        # this are typically visually indistinguishable and can skew the fitness.
        normalized_psnr = min(psnr_val, 60.0) / 60.0
        
        # Robustness is represented as (1 - HD), since lower HD is better.
        # The final fitness is a weighted sum of the two objectives.
        fitness = (w1 * normalized_psnr) + (w2 * (1 - hd_val))
        fitness_scores[i] = fitness
        
    # Since pyswarms performs minimization, we return the negative of our fitness score.
    return -fitness_scores

def optimize_alpha(host_img, watermark_img, scrambled_wm, constants):
    """
    Initializes and runs the Particle Swarm Optimization to find the optimal alpha.

    Args:
        host_img (np.ndarray): The original host image.
        watermark_img (np.ndarray): The original (unscrambled) watermark.
        scrambled_wm (np.ndarray): The scrambled watermark to be embedded.
        constants (dict): A dictionary of system parameters.

    Returns:
        float: The best `alpha` value found by the PSO.
    """
    print("Running Particle Swarm Optimization to find the best alpha...")

    # PSO options for the `pyswarms` library. These are standard PSO hyperparameters.
    # c1: cognitive parameter, c2: social parameter, w: inertia weight
    options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
    
    # Define the search space for alpha. Here, we search for alpha between 0.1 and 10.0.
    bounds = (np.ones(1) * 0.1, np.ones(1) * 10.0)
    
    # Initialize the Global-best PSO optimizer.
    # We are optimizing a single dimension (alpha).
    optimizer = ps.single.GlobalBestPSO(
        n_particles=15, 
        dimensions=1, 
        options=options, 
        bounds=bounds
    )

    # Run the optimization.
    # We use a lambda function to pass the required static arguments (images, constants)
    # to the fitness function, as the optimizer only passes the particle positions (`alphas`).
    cost, pos = optimizer.optimize(
        lambda alphas: _fitness_function(alphas, host_img, watermark_img, scrambled_wm, constants),
        iters=30  # Number of iterations to run the optimization.
    )
    
    best_alpha = pos[0]
    print(f"Optimization complete. Best alpha found: {best_alpha:.4f} with cost: {-cost:.4f}")
    
    return best_alpha
