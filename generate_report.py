import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg') # Safe for server/headless environments
import matplotlib.pyplot as plt
from skimage import io
from collections import defaultdict
import logging
from typing import Dict, Any, Optional

# Set up logging to console
logging.basicConfig(level=logging.INFO, format='%(message)s')

def load_results(filename: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(filename):
        logging.error(f"Error: Results file '{filename}' not found.")
        return None
    with open(filename, 'r') as f:
        return json.load(f)

def generate_combined_chart(results: Dict[str, Any], save_dir: str) -> None:
    """Generates the Master Bar Chart (HD vs NCC)."""
    logging.info("Generating combined metrics chart...")
    
    avg_hd = defaultdict(list)
    avg_ncc = defaultdict(list)

    # Aggregate data
    for img_name, img_results in results.items():
        for attack_name, metrics in img_results.items():
            if attack_name == "no_attack": continue
            
            # Use 1.0 (fail) for HD if missing, 0.0 (fail) for NCC if missing
            avg_hd[attack_name].append(metrics.get('hd', 1.0)) 
            avg_ncc[attack_name].append(metrics.get('ncc', 0.0))

    labels = sorted(avg_hd.keys())
    if not labels:
        logging.warning("No attack data found to chart.")
        return

    hd_values = [np.mean(avg_hd[k]) for k in labels]
    ncc_values = [np.mean(avg_ncc[k]) for k in labels]

    # Plotting
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(16, 8)) # Wider figure for readability

    ax.bar(x - width/2, hd_values, width, label='Hamming Distance (Lower is Better)', color='#d62728', alpha=0.8)
    ax.bar(x + width/2, ncc_values, width, label='NCC (Higher is Better)', color='#1f77b4', alpha=0.8)

    ax.set_ylabel('Score')
    ax.set_title('Robustness Summary: HD vs NCC (Batch Average)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, label='Random Guessing')

    plt.tight_layout()
    chart_path = os.path.join(save_dir, 'batch_robustness_chart.png')
    plt.savefig(chart_path)
    plt.close()
    logging.info(f"Saved combined chart -> {chart_path}")

def generate_attack_visualizations(results: Dict[str, Any], root_output_dir: str, save_dir: str, target_image: Optional[str] = None) -> None:
    """Generates visual grids looking in root_output_dir/subfolders."""
    
    # 1. Determine which image to visualize
    if target_image and target_image in results:
        image_filename = target_image
    else:
        image_filename = next(iter(results.keys()), None)
        if target_image:
            logging.warning(f"Target '{target_image}' not in results. Using '{image_filename}'.")

    if not image_filename:
        logging.warning("No images found in results.")
        return

    logging.info(f"Generating visual examples using image: {image_filename}")
    img_data = results[image_filename]
    base_name = image_filename.replace('.png', '')

    # 2. Group attacks by type
    attack_groups = defaultdict(list)
    for attack_name in img_data:
        if attack_name == "no_attack": continue
        
        # Split logic: "gaussian_noise_0.1" -> "gaussian_noise"
        parts = attack_name.split("_")
        if len(parts) > 1 and parts[-1].replace('.', '', 1).isdigit():
            attack_type = "_".join(parts[:-1]) 
        else:
            attack_type = attack_name
        attack_groups[attack_type].append(attack_name)

    # 3. Generate Charts
    for attack_type, attack_names in attack_groups.items():
        attack_names.sort()
        cols = len(attack_names)
        
        # Dynamic figure size
        fig, axes = plt.subplots(2, cols, figsize=(max(cols * 3, 6), 7))
        if cols == 1: axes = axes.reshape(2, 1)

        fig.suptitle(f"Attack Analysis: {attack_type.replace('_', ' ').title()} ({image_filename})", fontsize=16)

        for i, attack_name in enumerate(attack_names):
            metrics = img_data.get(attack_name, {})
            
            # --- PATH CONSTRUCTION (The Important Part) ---
            # We look inside the subfolders created by main.py
            att_path = os.path.join(root_output_dir, "attacked_images", f"attacked_{base_name}_{attack_name}.png")
            wm_path = os.path.join(root_output_dir, "extracted_watermarks", f"extracted_wm_{base_name}_{attack_name}.png")
            
            # Top Row: Attacked Image
            ax_top = axes[0, i]
            if os.path.exists(att_path):
                try:
                    img = io.imread(att_path)
                    ax_top.imshow(img, cmap='gray')
                    param = attack_name.split("_")[-1]
                    ax_top.set_title(f"Param: {param}\nPSNR: {metrics.get('psnr',0):.1f}dB", fontsize=10)
                except:
                    ax_top.text(0.5, 0.5, "Read Error", ha='center')
            else:
                # Debug info on plot if missing
                ax_top.text(0.5, 0.5, "Img Not Found", ha='center', color='red')
            ax_top.axis('off')
            
            # Bottom Row: Extracted Watermark
            ax_bot = axes[1, i]
            if os.path.exists(wm_path):
                try:
                    wm = io.imread(wm_path)
                    ax_bot.imshow(wm, cmap='gray')
                    
                    # Color code results: Blue = Good, Red = Bad
                    hd = metrics.get('hd', 1.0)
                    color = 'blue' if hd < 0.2 else ('red' if hd > 0.4 else 'black')
                    
                    ax_bot.set_title(f"NCC: {metrics.get('ncc',0):.2f}\nHD: {metrics.get('hd',0):.2f}", fontsize=10, color=color)
                except:
                    ax_bot.text(0.5, 0.5, "Read Error", ha='center')
            else:
                ax_bot.text(0.5, 0.5, "WM Not Found", ha='center', color='red')
            ax_bot.axis('off')

        plt.tight_layout()
        out_path = os.path.join(save_dir, f"viz_{attack_type}.png")
        plt.savefig(out_path)
        plt.close()
        logging.info(f"Saved visualization -> {out_path}")

def run_reporting(results_file: str, root_output_dir: str, target_image: Optional[str] = None):
    # 1. Create the 'vis' folder
    vis_dir = os.path.join(root_output_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)
    logging.info(f"Saving reports to: {vis_dir}")

    # 2. Load Results
    results = load_results(results_file)
    if not results:
        return

    # 3. Generate
    generate_combined_chart(results, vis_dir)
    generate_attack_visualizations(results, root_output_dir, vis_dir, target_image)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python generate_report.py <results.json> <root_output_dir> [target_image]")
        sys.exit(1)
        
    res_file = sys.argv[1]
    out_dir = sys.argv[2]
    tgt_img = sys.argv[3] if len(sys.argv) > 3 else None
    
    run_reporting(res_file, out_dir, tgt_img)