# Watermarking Optimization with DWT-SVD and PSO

This project implements a digital image watermarking scheme using Discrete Wavelet Transform (DWT), Singular Value Decomposition (SVD), and Particle Swarm Optimization (PSO) for optimal embedding strength. The goal is to balance imperceptibility (how invisible the watermark is) and robustness (how well the watermark survives attacks).

The original paper, "Enhancing Image Watermarking: An Innovative Multi-Objective Genetic Algorithm-Based DWT-SVD Approach for Robustness and Imperceptibility," utilized a Multi-Objective Genetic Algorithm (MOGA). This project replaces MOGA with Particle Swarm Optimization (PSO) to find the optimal embedding parameter (`alpha`), aiming for faster and potentially more efficient optimization.

## Methodology Overview

1.  **Discrete Wavelet Transform (DWT)**: Decomposes the host image into four frequency sub-bands (LL, HL, LH, HH). The HL band is chosen for watermark embedding due to its balance of imperceptibility and robustness.
2.  **Singular Value Decomposition (SVD)**: Applied to the selected DWT sub-band to extract stable structural components (singular values). These values are then modified to embed the watermark data. The watermark itself is also subjected to SVD.
3.  **Arnold Transform**: Scrambles the binary watermark image to enhance security and spread its information across the host image, making it more resilient to localized attacks. An inverse Arnold Transform is applied during extraction.
4.  **Particle Swarm Optimization (PSO)**: This is the core optimization component. PSO is used to find the optimal `alpha` (embedding strength) by optimizing a composite fitness function that balances:
    *   **Imperceptibility**: Measured by Peak Signal-to-Noise Ratio (PSNR), aiming for higher values.
    *   **Robustness**: Measured by Hamming Distance (HD) between the original and extracted watermark after an attack, aiming for lower values.
    *   The fitness function combines these two objectives with configurable weights.

## Implemented Attacks

To evaluate the robustness of the watermarking scheme, the watermarked images are subjected to various common image processing attacks:

*   **Gaussian Noise**: Adds random noise to the image (with different `sigma` values).
*   **Rotation**: Rotates the image by a specified angle (e.g., 2 and 5 degrees).
*   **Cropping**: Blacks out a central portion of the image (with different `crop_fraction` values).
*   **JPEG Compression**: Applies lossy JPEG compression (with different `quality` settings).

## Setup and Installation

1.  **Clone the repository (if not already done):**
    ```bash
    git clone <repository_url>
    cd finalProject
    ```
2.  **Create a virtual environment:**
    ```bash
    python3 -m venv .venv
    ```
3.  **Activate the virtual environment:**
    ```bash
    source .venv/bin/activate
    ```
    *(On Windows, use `.venv\Scripts\activate`)*
4.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

To run the watermarking process and evaluate its performance against various attacks:

```bash
source .venv/bin/activate
python3 main.py
```

The script will:
1.  Load Kodak images (`kodim*.png`) from the root directory.
2.  Generate a random binary watermark.
3.  For each image:
    *   Perform PSO to find the optimal `alpha` value.
    *   Embed the watermark using DWT-SVD.
    *   Evaluate the "no-attack" scenario.
    *   Apply a series of predefined attacks to the watermarked image.
    *   Extract the watermark from the attacked image.
    *   Calculate PSNR, NCC (Normalized Cross-Correlation), and HD for each scenario.
4.  Save visual comparisons (original, watermarked, extracted watermark) for each image and each attack in the `output/` directory.
5.  Print a summary table of all metrics to the console.

## Results

The `output/` directory will contain `.png` files showing visual comparisons for each image under different attacks. The console output provides a detailed table of PSNR, NCC, and HD values, allowing for quantitative analysis of imperceptibility and robustness.

Higher PSNR indicates better imperceptibility. For robustness, higher NCC (closer to 1) and lower HD (closer to 0) indicate better watermark recovery.

## Project Structure

*   `main.py`: Orchestrates the entire watermarking pipeline.
*   `watermarking/`: Contains core watermarking modules.
    *   `arnold.py`: Implementation of the Arnold Transform.
    *   `attacks.py`: Functions for applying various image attacks.
    *   `dwt_svd.py`: DWT-SVD embedding and extraction logic.
    *   `metrics.py`: Functions for calculating PSNR, NCC, and HD.
    *   `pso.py`: Particle Swarm Optimization implementation for `alpha` tuning.
    *   `visualization.py`: Functions for displaying and saving image comparisons.
*   `requirements.txt`: Python package dependencies.
*   `kodim*.png`: Sample host images (Kodak Lossless True Color Image Suite).
*   `output/`: Directory where all generated images and visualizations are saved.
*   `tests/`: Unit tests for various components.

## Further Work / Improvements

*   Implement additional types of attacks (e.g., geometric attacks, filtering attacks).
*   Explore multi-objective PSO to optimize `alpha` and other parameters simultaneously.
*   Conduct a more extensive comparative analysis with the MOGA approach from the original paper.
*   Integrate command-line arguments for easier configuration of parameters and attacks.
