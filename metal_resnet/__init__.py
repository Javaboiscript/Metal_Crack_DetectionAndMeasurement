"""
Metal Crack Detection System
Module for UNet-based crack detection and analysis
"""

from .mask_generator import generate_mask, get_test_transform
from .crack_analysis import analyze_crack_mask

__version__ = "1.0.0"
__all__ = ["generate_mask", "get_test_transform", "analyze_crack_mask"]
