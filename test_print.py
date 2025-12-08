# test_print.py
# type: ignore
import logging
from logger import get_global_logger

logger = get_global_logger()
logger.info("hello")