# prepare_watermark.py
import logging
from logger import get_global_logger

from skimage import io
from skimage.color import rgb2gray
import numpy as np

def prepare_watermark(input_path: str = "usu.png", output_path: str = "usu_binary_40.png", threshold: float = 0.5) -> None:
    """
    Loads an image, converts it to grayscale, binarizes it, and saves it.
    """
    logger = get_global_logger()
    try:
        # Load the image
        image = io.imread(input_path)
        logger.info(f"Loaded image: {input_path}")

        # Convert to grayscale if it has color channels
        if image.ndim == 3:
            grayscale_image = rgb2gray(image)
        else:
            grayscale_image = image

        # Binarize the image
        binary_watermark = (grayscale_image > threshold).astype(np.uint8)

        # Save the binary watermark
        io.imsave(output_path, binary_watermark * 255)
        logger.info(f"Saved binary watermark to: {output_path}")
        
    except FileNotFoundError:
        logger.error(f"Input file {input_path} not found.")

if __name__ == "__main__":
    prepare_watermark()
