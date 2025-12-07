# generate_report.py
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg') # Use the 'Agg' backend for non-interactive environments
import matplotlib.pyplot as plt
from skimage import io, transform
from collections import defaultdict

def load_results(filename="results.json"):
    """Loads the results from a JSON file."""
    if not os.path.exists(filename):
        print(f"Error: {filename} not found. Please run main.py first to generate results.", flush=True)
        return None
    with open(filename, 'r') as f:
        return json.load(f)

def generate_bar_charts(results):
    """Generates and saves bar charts for average HD and SSIM per attack."""
    print("Generating bar charts...", flush=True)
    if not results:
        print("No results to generate bar charts.", flush=True)
        return

    first_image_results = next(iter(results.values()))
    attack_names = sorted(first_image_results.keys())

    avg_hd = {attack: [] for attack in attack_names}
    avg_ssim = {attack: [] for attack in attack_names}

    for img_results in results.values():
        for attack_name, metrics in img_results.items():
            avg_hd[attack_name].append(metrics.get('hd', np.nan))
            avg_ssim[attack_name].append(metrics.get('ssim', np.nan))

    mean_hd = {k: np.nanmean(v) for k, v in avg_hd.items()}
    mean_ssim = {k: np.nanmean(v) for k, v in avg_ssim.items()}
    
    plt.figure(figsize=(16, 8))
    plt.bar(mean_hd.keys(), mean_hd.values(), color='skyblue')
    plt.xlabel('Attack Type')
    plt.ylabel('Average Hamming Distance (HD)')
    plt.title('Average Hamming Distance per Attack')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    hd_chart_path = os.path.join('output', 'hd_vs_attack_chart.png')
    plt.savefig(hd_chart_path)
    plt.close()
    print(f"Saved HD bar chart to {hd_chart_path}", flush=True)

    plt.figure(figsize=(16, 8))
    plt.bar(mean_ssim.keys(), mean_ssim.values(), color='lightgreen')
    plt.xlabel('Attack Type')
    plt.ylabel('Average Structural Similarity (SSIM)')
    plt.title('Average Structural Similarity per Attack')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.05)
    plt.tight_layout()
    ssim_chart_path = os.path.join('output', 'ssim_vs_attack_chart.png')
    plt.savefig(ssim_chart_path)
    plt.close()
    print(f"Saved SSIM bar chart to {ssim_chart_path}", flush=True)

def generate_attack_visualizations(results, image_filename_base, output_dir):
    """
    Generates a separate visualization for each type of attack, showing different
    strengths in a row.
    """
    print(f"Generating attack visualizations for {image_filename_base}...", flush=True)
    if not results or image_filename_base not in results:
        print(f"Error: Results for {image_filename_base} not found.", flush=True)
        return

    img_data = results[image_filename_base]
    base_name = image_filename_base.replace('.png', '')
    
    # Group attacks by type (e.g., 'gaussian_noise', 'rotation')
    attack_groups = defaultdict(list)
    for attack_name in img_data:
        if attack_name == "no_attack":
            continue
        attack_type = '_'.join(attack_name.split('_')[:-1])
        attack_groups[attack_type].append(attack_name)

    # Generate a plot for each attack type
    for attack_type, attack_names in attack_groups.items():
        attack_names.sort()
        num_strengths = len(attack_names)
        
        fig, axes = plt.subplots(2, num_strengths, figsize=(num_strengths * 2.5, 5))
        if num_strengths == 1: # Ensure axes is always a 2D array
            axes = np.array([axes]).reshape(2,1)

        fig.suptitle(f"Attack: {attack_type.replace('_', ' ').title()}", fontsize=14)

        for i, attack_name in enumerate(attack_names):
            metrics_attack = img_data.get(attack_name, {})
            
            # Top Row: Attacked Images
            attacked_image_path = os.path.join(output_dir, f"attacked_{base_name}_{attack_name}.png")
            try:
                attacked_image = io.imread(attacked_image_path, as_gray=True)
                ax_top = axes[0, i]
                ax_top.imshow(attacked_image, cmap='gray')
                strength = attack_name.split('_')[-1]
                ax_top.set_title(f"Strength: {strength}", fontsize=10)
                ax_top.axis('off')
            except FileNotFoundError:
                axes[0, i].axis('off')
                axes[0,i].text(0.5, 0.5, 'Img not found', ha='center', va='center')


            # Bottom Row: Extracted Watermarks
            extracted_wm_path = os.path.join(output_dir, f"extracted_wm_{base_name}_{attack_name}.png")
            try:
                extracted_wm = io.imread(extracted_wm_path, as_gray=True)
                ax_bottom = axes[1, i]
                ax_bottom.imshow(extracted_wm, cmap='gray')
                ax_bottom.set_title(f"HD: {metrics_attack.get('hd', np.nan):.3f}\nNCC: {metrics_attack.get('ncc', np.nan):.3f}", fontsize=8)
                ax_bottom.axis('off')
            except FileNotFoundError:
                axes[1, i].axis('off')
                axes[1,i].text(0.5, 0.5, 'WM not found', ha='center', va='center')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        attack_viz_path = os.path.join(output_dir, f"attack_viz_{base_name}_{attack_type}.png")
        plt.savefig(attack_viz_path, dpi=200)
        plt.close()
        print(f"Saved attack visualization to {attack_viz_path}", flush=True)

def main():
    """Main function for report generation."""
    print("Starting generate_report.py.", flush=True)
    results = load_results()
    if results:
        print("Successfully loaded results.json.", flush=True)
        generate_bar_charts(results)
        generate_attack_visualizations(results, "kodim01.png", "output")
    else:
        print("Failed to load results.json.", flush=True)
    print("Finished generate_report.py.", flush=True)

if __name__ == "__main__":
    main()
