import numpy as np
import os
import yaml
import glob
import logging
import time
import argparse
import json
from skimage import io, transform
from typing import Dict, List, Any, Tuple, Callable, Optional

# --- Local Imports ---
from watermarking import dwt_svd, arnold, pso_swarm, metrics, attack_suite
from watermarking.data_models import AttackResult

def setup_logging(output_dir: str) -> logging.Logger:
    """Sets up a global logger that writes to both file and console."""
    log_path = os.path.join(output_dir, 'execution.log')
    
    logger = logging.getLogger("global")
    logger.setLevel(logging.INFO)
    logger.handlers = [] # Clear existing handlers

    # File Handler
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)
    
    return logger

def add_image_log_handler(image_path: str, output_dir: str) -> logging.Logger:
    """Creates a separate log file for each image in a 'logs' subfolder."""
    base_name = os.path.basename(image_path).replace('.png', '')
    
    # Create logs subfolder
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    
    log_path = os.path.join(log_dir, f"log_{base_name}.txt")
    
    logger = logging.getLogger(f"img_{base_name}")
    logger.setLevel(logging.INFO)
    logger.handlers = []

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(file_handler)
    
    # Also attach global console handler so we see it on screen
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)

    return logger

def _evaluate_and_log_results(watermark_orig: np.ndarray, extracted_final: np.ndarray, host_image: np.ndarray, watermarked_image_clipped: np.ndarray, constants: Dict[str, Any], best_alpha: float, image_filename_base: str, attack_name: str, output_dir: str, logger: logging.Logger, attacked_image: Optional[np.ndarray] = None) -> AttackResult:
    """
    Calculates metrics, logs results, and saves images into ORGANIZED subfolders.

    the extracted_final is the final watermark after inverse Arnold transform.
    1. Calculates PSNR, NCC, HD.
    2. Logs results to the provided logger.
    3. Saves images into structured subfolders:
         - setup_images/: Host and Original Watermark
            - watermarked_images/: Clean Watermarked Image
            - attacked_images/: Attacked Images
            - extracted_watermarks/: Extracted Watermarks
    4. Returns an AttackResult dataclass instance.
    """
    # 1. Calculate Metrics (PSNR, NCC, HD)
    psnr_val, ncc_val, hd_val = metrics.calculate_metrics(
        watermark_orig, extracted_final, host_image, watermarked_image_clipped,
        max_intensity_value=constants['max_intensity']
    )

    # 2. Log to console/file
    logger.info(f"    - {attack_name:<20} -> PSNR: {psnr_val:6.2f} dB | NCC: {ncc_val:6.4f} | HD: {hd_val:6.4f}")

    # 3. Save Images (Organized Logic)
    base_name = os.path.basename(image_filename_base).replace('.png', '')
    
    # Binarize extracted watermark for saving (makes it look clean)
    extracted_binary = (extracted_final > np.mean(extracted_final)).astype(np.uint8) * 255

    # --- FOLDER 1: Setup Images (Host & Original Watermark) ---
    setup_dir = os.path.join(output_dir, "setup_images")
    os.makedirs(setup_dir, exist_ok=True)
    
    host_path = os.path.join(setup_dir, f"host_{base_name}.png")
    if not os.path.exists(host_path):
        io.imsave(host_path, host_image.astype(np.uint8))

    wm_orig_path = os.path.join(setup_dir, f"watermark_orig_{base_name}.png")
    if not os.path.exists(wm_orig_path):
        io.imsave(wm_orig_path, (watermark_orig * 255).astype(np.uint8))

    # --- FOLDER 2: Watermarked Images (Clean) ---
    if attack_name == "no_attack":
        wm_img_dir = os.path.join(output_dir, "watermarked_images")
        os.makedirs(wm_img_dir, exist_ok=True)
        io.imsave(os.path.join(wm_img_dir, f"watermarked_{base_name}.png"), watermarked_image_clipped.astype(np.uint8))

    # --- FOLDER 3: Attacked Images ---
    if attacked_image is not None:
        attacks_dir = os.path.join(output_dir, "attacked_images")
        os.makedirs(attacks_dir, exist_ok=True)
        io.imsave(os.path.join(attacks_dir, f"attacked_{base_name}_{attack_name}.png"), attacked_image.astype(np.uint8))

    # --- FOLDER 4: Extracted Watermarks ---
    extracted_dir = os.path.join(output_dir, "extracted_watermarks")
    os.makedirs(extracted_dir, exist_ok=True)
    io.imsave(os.path.join(extracted_dir, f"extracted_wm_{base_name}_{attack_name}.png"), extracted_binary.astype(np.uint8))
    
    return AttackResult(
        name=attack_name,
        psnr=psnr_val,
        ncc=ncc_val,
        hd=hd_val,
        ssim=0.0, # Placeholder (SSIM removed)
        alpha=best_alpha,
        image=image_filename_base
    )

def process_image(img_path: str, watermark_orig: np.ndarray, scrambled_wm: np.ndarray, constants: Dict[str, Any], output_dir: str, attacks_to_apply: Dict[str, Tuple[Callable, Dict[str, Any]]], logger: logging.Logger, skip_pso: bool = False) -> Dict[str, AttackResult]:
    """
    Runs the pipeline for a single image: PSO -> Embed -> Extract -> Attacks.

    Returns a dictionary of AttackResult objects keyed by attack name.
    """
    image_filename = os.path.basename(img_path)
    logger.info(f"--- Processing Image: {image_filename} ---")
    start_time = time.time()

    # Load and Preprocess Host Image
    try:
        host_image_orig = io.imread(img_path, as_gray=True)
    except Exception as e:
        logger.error(f"Error loading image {img_path}: {e}")
        return {}

    host_image = transform.resize(host_image_orig, tuple(constants['images']['host_resize']), anti_aliasing=True)
    host_image = (host_image * constants['max_intensity']).astype(np.float64)

    # 1. OPTIMIZATION (Robust PSO)
    if skip_pso:
        best_alpha = 5.0 # High default if skipping
        logger.info("Skipping PSO and using default alpha 5.0")
    else:
        # Calls the robust PSO function
        best_alpha = pso_swarm.optimize_alpha(host_image, watermark_orig, scrambled_wm, constants, image_filename, output_dir)

    logger.info(f"  - Using Alpha: {best_alpha:.4f}")

    # 2. EMBEDDING
    watermarked_image, keys = dwt_svd.embed_watermark(
        host_image, scrambled_wm, best_alpha,
        wavelet=constants['dwt']['wavelet'], level=constants['dwt']['level']
    )
    watermarked_image_clipped = np.clip(watermarked_image, 0, constants['max_intensity'])

    all_results = {}

    # 3. EVALUATION (No Attack)
    logger.info("  - Evaluating Clean (No Attack)...")
    extracted_scrambled_no_attack = dwt_svd.extract_watermark(
        watermarked_image_clipped, keys, best_alpha, watermark_orig.shape,
        wavelet=constants['dwt']['wavelet'], level=constants['dwt']['level']
    )
    extracted_final_no_attack = arnold.inverse_arnold_transform(extracted_scrambled_no_attack, iterations=constants['arnold']['iterations'])
    
    all_results["no_attack"] = _evaluate_and_log_results(
        watermark_orig, extracted_final_no_attack, host_image, watermarked_image_clipped,
        constants, best_alpha, image_filename, "no_attack", output_dir, logger,
        attacked_image=watermarked_image_clipped
    )

    # 4. ATTACK SIMULATIONS
    logger.info(f"  - Running {len(attacks_to_apply)} Attacks...")
    for attack_name, (attack_func, params) in attacks_to_apply.items():
        # Apply Attack
        attacked_image = attack_func(watermarked_image_clipped.copy(), **params)

        # Extract
        extracted_scrambled_att = dwt_svd.extract_watermark(
            attacked_image, keys, best_alpha, watermark_orig.shape,
            wavelet=constants['dwt']['wavelet'], level=constants['dwt']['level']
        )
        extracted_final_att = arnold.inverse_arnold_transform(extracted_scrambled_att, iterations=constants['arnold']['iterations'])
        
        # Log
        all_results[attack_name] = _evaluate_and_log_results(
            watermark_orig, extracted_final_att, host_image, attacked_image,
            constants, best_alpha, image_filename, attack_name, output_dir, logger,
            attacked_image=attacked_image
        )

    end_time = time.time()
    logger.info(f"  - Finished {image_filename} in {end_time - start_time:.2f}s")
    return all_results

def save_results_to_json(results: Dict[str, Dict[str, AttackResult]], filename: str) -> None:
    # Convert AttackResult objects to dictionaries
    serializable_results = {
        img_name: {
            attack_name: result.__dict__ for attack_name, result in img_results.items()
        } for img_name, img_results in results.items()
    }
    
    with open(filename, 'w') as f:
        json.dump(serializable_results, f, indent=4)
    
    logging.getLogger("global").info(f"Results JSON saved to {filename}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Robust DWT-SVD Watermarking with PSO")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--attacks', type=str, default='all', help='Comma-separated list of attacks to run (or "all")')
    parser.add_argument('--only', type=str, help='Process only this specific image filename')
    parser.add_argument('--dry_run', action='store_true', help='Print configuration and exit')
    parser.add_argument('--skip_pso', action='store_true', help='Use default alpha instead of PSO optimization')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    
    # Load Config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    paths = config['paths']
    output_dir = paths['output_dir']
    os.makedirs(output_dir, exist_ok=True)
    
    # Setup Global Logger
    logger = setup_logging(output_dir)

    # Constants Dict
    constants = {
        'dwt': config['dwt'],
        'arnold': config['arnold'],
        'pso': config['pso'],
        'images': config['images'],
        'max_intensity': 255.0,
    }

    # Prepare Attacks (Using the new attack_suite module)
    attacks_to_apply = attack_suite.get_default_attacks()
    
    if args.attacks != 'all':
        selected_attacks = args.attacks.split(',')
        attacks_to_apply = {k: v for k, v in attacks_to_apply.items() if k in selected_attacks}
    
    # Prepare Images
    image_paths = sorted(glob.glob(paths['input_images']))
    if args.only:
        image_paths = [p for p in image_paths if os.path.basename(p) == args.only]

    if not image_paths:
        logger.error(f"No images found matching: {paths['input_images']}")
        return

    # Dry Run Check
    if args.dry_run:
        logger.info("--- DRY RUN MODE ---")
        logger.info(f"Config: {args.config}")
        logger.info(f"Output: {output_dir}")
        logger.info(f"Images ({len(image_paths)}): {[os.path.basename(p) for p in image_paths]}")
        logger.info(f"Attacks: {list(attacks_to_apply.keys())}")
        return

    # Load Watermark
    logger.info("Loading watermark logo...")
    try:
        watermark_orig_loaded = io.imread(paths['watermark'], as_gray=True)
        # Binarize watermark
        watermark_orig = (watermark_orig_loaded > np.mean(watermark_orig_loaded)).astype(np.float64)
        scrambled_wm = arnold.arnold_transform(watermark_orig, iterations=constants['arnold']['iterations'])
    except Exception as e:
        logger.error(f"Failed to load watermark: {e}")
        return

    # --- MAIN PROCESSING LOOP ---
    all_image_results = {}
    
    for img_path in image_paths:
        # Create a dedicated logger for this image to keep console clean
        image_logger = add_image_log_handler(img_path, output_dir)
        
        results = process_image(
            img_path, watermark_orig, scrambled_wm, constants, output_dir, 
            attacks_to_apply, image_logger, skip_pso=args.skip_pso
        )
        
        all_image_results[os.path.basename(img_path)] = results
        
    logger.info("Batch processing complete.")

    # Save JSON Results
    save_results_to_json(all_image_results, filename=paths['results_json'])

    # --- GENERATE REPORT ---
    logger.info("--- Generating Visual Report ---")
    
    # We want charts in a specific folder, not just the root output
    report_output_dir = os.path.join(output_dir, "vis")
    os.makedirs(report_output_dir, exist_ok=True)
    
    # Pass the ROOT output directory so it can find the subfolders (attacked_images, etc)
    #report_generator.run_reporting(paths['results_json'], output_dir)

if __name__ == "__main__":
    main()