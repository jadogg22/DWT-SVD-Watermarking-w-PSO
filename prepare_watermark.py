# prepare_watermark.py
from skimage import io
from skimage.color import rgb2gray
import numpy as np

def prepare_watermark(input_path="usu.png", output_path="usu_binary_40.png", threshold=0.5):
    """
    Loads an image, converts it to grayscale, binarizes it, and saves it.
    """
    try:
        # Load the image
        image = io.imread(input_path)
        print(f"Loaded image: {input_path}")

        # Convert to grayscale if it has color channels
        if image.ndim == 3:
            grayscale_image = rgb2gray(image)
        else:
            grayscale_image = image

        # Binarize the image: pixels > threshold become 1 (white), others 0 (black)
        # Assuming the logo is the lighter part. If the logo is dark on a light background,
        # we might need to invert it. Let's assume white logo on dark background for now.
        binary_watermark = (grayscale_image > threshold).astype(np.uint8)

        # Save the binary watermark
        # We need to scale it to 0-255 for saving as a viewable image file
        io.imsave(output_path, binary_watermark * 255)
        print(f"Saved binary watermark to: {output_path}")
        
    except FileNotFoundError:
        print(f"Error: Input file {input_path} not found.")

if __name__ == "__main__":
    prepare_watermark()
