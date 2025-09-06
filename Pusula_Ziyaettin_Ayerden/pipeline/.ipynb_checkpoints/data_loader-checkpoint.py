"""
Data Loader Module
Handles loading and initial inspection of the dataset
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any


class DataLoader:
    """Handles data loading and initial inspection operations"""
    
    def __init__(self, file_path: str):
        """
        Initialize DataLoader
        
        Args:
            file_path (str): Path to the Excel file
        """
        self.file_path = file_path
        self.df = None
        self.initial_info = {}
    
    def load_data(self) -> pd.DataFrame:
        """
        Load data from Excel file
        
        Returns:
            pd.DataFrame: Loaded dataset
        """
        print("=== VERİ YÜKLEME ===")
        self.df = pd.read_excel(self.file_path)
        print(f"Veri yüklendi: {self.df.shape[0]} satır x {self.df.shape[1]} sütun")
        return self.df
    
    def get_initial_info(self) -> Dict[str, Any]:
        """
        Get initial information about the dataset
        
        Returns:
            Dict[str, Any]: Initial dataset information
        """
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")
        
        self.initial_info = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'categorical_unique_counts': {}
        }
        
        # Get unique value counts for categorical columns
        for col in self.df.select_dtypes(include="object").columns:
            self.initial_info['categorical_unique_counts'][col] = self.df[col].nunique()
        
        return self.initial_info
    
    def display_head(self, n: int = 5) -> pd.DataFrame:
        """
        Display first n rows of the dataset
        
        Args:
            n (int): Number of rows to display
            
        Returns:
            pd.DataFrame: First n rows
        """
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")
        
        print(f"=== İLK {n} GÖZLEM ===")
        return self.df.head(n)
    
    def get_categorical_info(self) -> Dict[str, int]:
        """
        Get unique value counts for categorical columns
        
        Returns:
            Dict[str, int]: Dictionary with column names and unique value counts
        """
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")
        
        categorical_info = {}
        for col in self.df.select_dtypes(include="object").columns:
            categorical_info[col] = self.df[col].nunique()
        
        print("=== KATEGORİK KOLONLARIN EŞSİZ DEĞER SAYISI ===")
        for col, count in categorical_info.items():
            print(f"{col}: {count} unique values")
        
        return categorical_info
    
    def get_dataframe(self) -> pd.DataFrame:
        """
        Get the loaded dataframe
        
        Returns:
            pd.DataFrame: The loaded dataset
        """
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load_data() first.")
        
        return self.df
