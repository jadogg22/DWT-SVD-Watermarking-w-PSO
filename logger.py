# logger.py
import logging
import os

def setup_logger(name: str, log_file: str, level: int = logging.INFO) -> logging.Logger:
    """Function to setup as many loggers as you want"""
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    handler = logging.FileHandler(log_file)        
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    return logger

def get_global_logger() -> logging.Logger:
    """Returns a globally accessible logger."""
    return logging.getLogger("global")

def add_image_log_handler(image_name: str, output_dir: str) -> logging.Logger:
    """Adds a file handler for a specific image to the global logger."""
    log_path = os.path.join(output_dir, f"{os.path.basename(image_name).replace('.png', '')}.log")
    
    # Create a unique logger for each image to avoid duplicate handlers
    image_logger_name = f"image_{image_name}"
    image_logger = logging.getLogger(image_logger_name)
    
    # Prevent adding handlers if they already exist
    if any(isinstance(h, logging.FileHandler) and h.baseFilename == log_path for h in image_logger.handlers):
        return image_logger

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler = logging.FileHandler(log_path, mode='w') # Overwrite log for each run
    handler.setFormatter(formatter)
    
    image_logger.setLevel(logging.INFO)
    image_logger.addHandler(handler)
    
    # Also send image logs to the global logger's stream
    global_logger = get_global_logger()
    for h in global_logger.handlers:
        image_logger.addHandler(h)

    return image_logger

# -- Initial Setup --
# Create a global logger to catch all logs.
# This can be configured to also print to console.
global_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(global_formatter)

file_handler = logging.FileHandler('report_gen.log', mode='w')
file_handler.setFormatter(global_formatter)

# Configure the root logger to catch everything
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.addHandler(stream_handler)
root_logger.addHandler(file_handler)

# Configure the global logger instance
global_logger = logging.getLogger("global")
global_logger.propagate = False # Prevent double-logging to root
global_logger.setLevel(logging.INFO)
global_logger.addHandler(stream_handler)
global_logger.addHandler(file_handler)
