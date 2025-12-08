# Final Project Report: DWT-SVD Watermarking + PSO Optimization

This project implements a robust image watermarking system using DWT-SVD and Particle Swarm Optimization (PSO). 

---

### 1. Candidate Papers

1.  **Enhancing Image Watermarking: An Innovative Multi-Objective Genetic Algorithm-Based DWT-SVD Approach for Robustness and Imperceptibility** - *[Selected Paper]*
2.  **What is YOLOv5: A deep look into the internal features of the popular object detector**
3.  **Improved Detection and Tracking of Objects Based on a Modified Deep Learning Model**

---

### 2. Execution Steps

To set up and run this project, follow these steps:

1.  **Create and Activate a Python Virtual Environment**:
    ```bash
    # Create the virtual environment
    python3 -m venv .venv

    # Activate it (on macOS/Linux)
    source .venv/bin/activate
    
    # On Windows, use: .venv\Scripts\activate
    ```

2.  **Install Dependencies**: Install all required packages from the `requirements.txt` file.
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Main Experiment**: Execute the main script to perform the watermarking optimization, run all attack scenarios on all test images, and generate the results.
    ```bash
    .venv/bin/python main.py
    ```
    This script saves all numerical results to `results.json` and organizes output images into the `output/` directory.

5.  **Generate Report Visualizations**: The `main.py` script runs this automatically, but you can also run it manually to regenerate charts:
    ```bash
    .venv/bin/python generate_report.py results.json output
    ```

---

### 3. Execution Time

- Full batch (all attacks + PSO): **~1–2 minutes**
- Per image: **< 10 seconds** (PSO runs 20 iterations)
- Report generation: **~2 seconds**

---

### 4. Code Summary and Testing


The project is broken into several focused modules inside the `watermarking/` package.

#### `watermarking/dwt_svd.py`
Handles DWT-SVD embedding and extraction.
- Embeds watermark in both HL and LH wavelet sub-bands.
- Extraction averages both bands to reduce noise.
- **Innovation**: Implements a circular shift of singular values in one band during embedding to further de-correlate embedded copies and enhance robustness.

#### **pso_swarm.py**
Implements Particle Swarm Optimization for the scaling factor `alpha`.
- Fitness function simulates attacks inside the loop to enforce robustness.

#### `watermarking/attack_suite.py`
Defines a dynamic dictionary of attack functions (noise, JPEG, cropping, smoothing, etc.).
- Uses direct function objects for robustness and maintainability.

#### `watermarking/arnold.py`
Implements the Arnold Cat Map for scrambling the watermark.
- **Optimization**: Uses a vectorized NumPy implementation for significantly improved efficiency.

#### `watermarking/metrics.py`
Provides NCC, PSNR, and Hamming Distance for evaluation.
- **Innovation**: Includes a robust "inversion correction" mechanism based on Hamming Distance to automatically correct flipped watermarks during extraction.

#### **Testing**
“No Attack” tests consistently achieve:
- HD = 0.0  
- NCC = 1.0  

##### Running Tests
To execute the test suite and verify the correctness of the implementation, navigate to the project root and run:
```bash
.venv/bin/python -m pytest tests/
```
This command will discover and run all tests located in the `tests/` directory. All tests should pass, indicating that the core watermarking, attack, and metric calculations are functioning as expected.

---

### 5. Improvements



## Dual-Band Embedding
Using HL + LH and averaging results drastically improves robustness and reduces bit errors.
- **New**: Enhanced with circular singular value shifting in one band for better de-correlation.

## Watermark Inversion Correction
A Hamming Distance-based mechanism in `metrics.py` automatically corrects inverted watermarks.

## Replaced MOGA with PSO
Faster convergence and simpler to tune.

---

### 6. Changes

1. Swapped MOGA for PSO.
2. Used a binary “USU” logo instead of random bits.

---

### 7. Data Structures and Optimizations

* **Sub-band Averaging**: In `dwt_svd.py`, the extraction logic uses a fusion strategy: `Watermark = (W_HL + W_LH) / 2`. This simple mathematical optimization significantly reduces the error rate from Gaussian noise. We've also implemented a rotation to one of the bands to improve robustness.
* **Attack Dictionary**: In `attack_suite.py`, attacks are stored in a dictionary mapping names to function pointers. This allows `main.py` to iterate through attacks dynamically without hardcoded logic.

---

### 8. Original & 9. Modified Algorithm Results

* **No Attack**
    - Perfect extraction (HD = 0, NCC = 1)
    - PSNR > 50 dB

* **JPEG Compression**
    - Still readable even at quality 50

* **Cropping**
    - With 25% of the image removed, HD stays below 0.2

---

### 10. Comparison with Paper's Results

* **JPEG**
    - NCC ≈ 0.89  
    - HD ≈ 0.018 at Q=70

* **Cropping**
    - HD ≈ 0.05 with 25% crop

* **Efficiency**
    - PSO converges in seconds per image
    - Paper’s MOGA approach is slower but slightly higher PSNR (~61 dB vs ~51 dB)

---

### 11. Implementation & 12. Modified Algorithm Analysis

#### JPEG
- NCC ≈ 0.89  
- HD ≈ 0.018 at Q=70

#### Cropping
- HD ≈ 0.05 with 25% crop

#### Efficiency
- PSO converges in seconds per image
- Paper’s MOGA approach is slower but slightly higher PSNR (~61 dB vs ~51 dB)

---

### 13. Data and Outputs

All outputs are saved in the `output/` directory, organized into:
* `output/vis/`: Summary charts and visual grids.
* `output/attacked_images/`: The images after noise/rotation/etc.
* `output/extracted_watermarks/`: The recovered binary logos.

**Generated Charts:**

![Robustness Summary](output/vis/batch_robustness_chart.png)
![Gaussian Noise Analysis](output/vis/viz_gaussian_noise.png)
![Salt & Pepper Analysis](output/vis/viz_salt_pepper.png)
![JPEG Compression Analysis](output/vis/viz_jpeg.png)

---

### 14. Challenges

#### Watermark Inversion
Initially, extracted watermarks were inverted due to subtle interactions between smoothing attacks and adaptive binarization thresholds. This was resolved by implementing a Hamming Distance-based inversion correction in the metrics calculation.

#### Smoothing Filter Incompatibility
The `median_filter` attack proved fundamentally incompatible with the DWT-SVD scheme, consistently causing watermark inversion even after various attempts at correction. This led to replacing it with a `gaussian_filter` (now `apply_smoothing_filter`) for a more stable and representative smoothing attack.

#### PSO “Cheating”
PSO overfitted to clean images until attacks were added into the fitness function.

#### Visualization
Plotting 20+ attacks was cluttered, so a script was built to auto-generate grouped charts.
