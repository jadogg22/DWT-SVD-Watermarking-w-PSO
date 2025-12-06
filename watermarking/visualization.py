# watermarking/visualization.py
import matplotlib.pyplot as plt

def show_images(original, watermarked, extracted_watermark, original_watermark, metrics, best_alpha, output_path=None):
    """
    Displays or saves the original, watermarked, and extracted images, along with performance metrics.
    """
    psnr_val, ncc, hd = metrics
    fig = plt.figure(figsize=(15, 6))
    
    plt.suptitle(f"Optimal Alpha (PSO): {best_alpha:.4f}", fontsize=16)

    plt.subplot(2,2,1)
    plt.title('Original Host Image')
    plt.imshow(original, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2,2,2)
    plt.title(f'Watermarked Image\nPSNR: {psnr_val:.2f} dB')
    plt.imshow(watermarked, cmap='gray')
    plt.axis('off')
    
    plt.subplot(2,2,3)
    plt.title('Original Watermark')
    plt.imshow(original_watermark, cmap='gray')
    plt.axis('off')

    plt.subplot(2,2,4)
    plt.title(f'Extracted Watermark\nNCC: {ncc:.4f}, HD: {hd:.4f}')
    plt.imshow(extracted_watermark, cmap='gray')
    plt.axis('off')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if output_path:
        plt.savefig(output_path)
        plt.close(fig)
    else:
        plt.show()
