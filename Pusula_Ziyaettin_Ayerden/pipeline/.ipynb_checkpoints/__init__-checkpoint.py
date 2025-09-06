"""
Pipeline Package
Modular data preprocessing pipeline for medical dataset
"""

from .data_loader import DataLoader
from .preprocessor import DataPreprocessor
from .encoder import DataEncoder

__version__ = "1.0.0"
__author__ = "Data Pipeline Team"

__all__ = [
    "DataLoader",
    "DataPreprocessor", 
    "DataEncoder"
]
