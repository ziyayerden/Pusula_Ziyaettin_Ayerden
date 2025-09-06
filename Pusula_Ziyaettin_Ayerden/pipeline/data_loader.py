"""
Veri Yükleme Modülü
Veri setinin yüklenmesi ve ilk inceleme işlemlerini yönetir
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any


class DataLoader:
    """Veri yükleme ve ilk inceleme işlemlerini yöneten sınıf"""
    
    def __init__(self, file_path: str):
        """
        DataLoader'ı başlatır
        
        Args:
            file_path (str): Excel dosyasının yolu
        """
        self.file_path = file_path  # Excel dosyasının yolu
        self.df = None  # Yüklenen veri çerçevesi
        self.initial_info = {}  # İlk veri bilgileri
    
    def load_data(self) -> pd.DataFrame:
        """
        Excel dosyasından veri yükler
        
        Returns:
            pd.DataFrame: Yüklenen veri seti
        """
        print("=== VERİ YÜKLEME ===")
        # Excel dosyasını pandas ile yükle
        self.df = pd.read_excel(self.file_path)
        print(f"Veri yüklendi: {self.df.shape[0]} satır x {self.df.shape[1]} sütun")
        return self.df
    
    def get_initial_info(self) -> Dict[str, Any]:
        """
        Veri seti hakkında ilk bilgileri alır
        
        Returns:
            Dict[str, Any]: İlk veri seti bilgileri
        """
        if self.df is None:
            raise ValueError("Veri henüz yüklenmedi. Önce load_data() çağırın.")
        
        # Temel veri seti bilgilerini topla
        self.initial_info = {
            'shape': self.df.shape,  # Veri boyutu (satır, sütun)
            'columns': list(self.df.columns),  # Sütun isimleri
            'dtypes': self.df.dtypes.to_dict(),  # Veri tipleri
            'missing_values': self.df.isnull().sum().to_dict(),  # Eksik değer sayıları
            'categorical_unique_counts': {}  # Kategorik sütunların unique değer sayıları
        }
        
        # Kategorik sütunlar için unique değer sayılarını hesapla
        for col in self.df.select_dtypes(include="object").columns:
            self.initial_info['categorical_unique_counts'][col] = self.df[col].nunique()
        
        return self.initial_info
    
    def display_head(self, n: int = 5) -> pd.DataFrame:
        """
        Veri setinin ilk n satırını gösterir
        
        Args:
            n (int): Gösterilecek satır sayısı
            
        Returns:
            pd.DataFrame: İlk n satır
        """
        if self.df is None:
            raise ValueError("Veri henüz yüklenmedi. Önce load_data() çağırın.")
        
        print(f"=== İLK {n} GÖZLEM ===")
        return self.df.head(n)
    
    def get_categorical_info(self) -> Dict[str, int]:
        """
        Kategorik sütunlar için unique değer sayılarını alır
        
        Returns:
            Dict[str, int]: Sütun isimleri ve unique değer sayıları sözlüğü
        """
        if self.df is None:
            raise ValueError("Veri henüz yüklenmedi. Önce load_data() çağırın.")
        
        categorical_info = {}
        # Object tipindeki sütunlar için unique değer sayılarını hesapla
        for col in self.df.select_dtypes(include="object").columns:
            categorical_info[col] = self.df[col].nunique()
        
        print("=== KATEGORİK KOLONLARIN EŞSİZ DEĞER SAYISI ===")
        for col, count in categorical_info.items():
            print(f"{col}: {count} unique values")
        
        return categorical_info
    
    def get_dataframe(self) -> pd.DataFrame:
        """
        Yüklenen veri çerçevesini alır
        
        Returns:
            pd.DataFrame: Yüklenen veri seti
        """
        if self.df is None:
            raise ValueError("Veri henüz yüklenmedi. Önce load_data() çağırın.")
        
        return self.df
