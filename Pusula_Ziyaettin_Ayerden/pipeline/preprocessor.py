"""
Ön İşleme Modülü
Eksik değer doldurma, veri temizleme ve tip dönüşümleri dahil olmak üzere
veri ön işleme operasyonlarını yönetir
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import LabelEncoder
from typing import Dict, List, Any


class DataPreprocessor:
    """Veri ön işleme operasyonlarını yöneten sınıf"""
    
    def __init__(self):
        """DataPreprocessor'ı başlatır"""
        self.df = None  # İşlenecek veri çerçevesi
        self.imputers = {}  # Kullanılan imputer'lar
        self.label_encoders = {}  # Kullanılan label encoder'lar
        self.preprocessing_info = {}  # Ön işleme bilgileri
    
    def set_dataframe(self, df: pd.DataFrame) -> None:
        """
        Ön işlenecek veri çerçevesini ayarlar
        
        Args:
            df (pd.DataFrame): Giriş veri çerçevesi
        """
        self.df = df.copy()  # Veri çerçevesinin kopyasını al
    
    def convert_duration_columns(self) -> pd.DataFrame:
        """
        TedaviSuresi ve UygulamaSuresi kolonlarını sayısal hale çevirir
        
        Returns:
            pd.DataFrame: Dönüştürülmüş süre kolonları ile veri çerçevesi
        """
        print("=== SÜRE KOLONLARINI SAYISAL HALE ÇEVİRME ===")
        
        # String kolonlardan sayısal değerleri çıkar
        self.df['TedaviSuresi'] = self.df['TedaviSuresi'].str.extract(r'(\d+)').astype(float)
        self.df['UygulamaSuresi'] = self.df['UygulamaSuresi'].str.extract(r'(\d+)').astype(float)
        
        print("TedaviSuresi ve UygulamaSuresi sayısal hale çevrildi")
        return self.df
    
    def clean_missing_values(self) -> pd.DataFrame:
        """
        Replace various missing value representations with pandas NA
        
        Returns:
            pd.DataFrame: Dataframe with cleaned missing values
        """
        print("=== EKSİK DEĞER TEMİZLEME ===")
        
        self.df = self.df.replace(["", " ", "nan", "NaN", "None"], pd.NA)
        
        print("Eksik değer temsilleri pandas NA ile değiştirildi")
        return self.df
    
    def get_missing_value_report(self) -> pd.DataFrame:
        """
        Generate missing value report
        
        Returns:
            pd.DataFrame: Missing value statistics
        """
        if self.df is None:
            raise ValueError("Dataframe not set. Call set_dataframe() first.")
        
        missing_df = pd.DataFrame({
            'Eksik Değer Sayısı': self.df.isnull().sum(),
            'Eksik Değer %': (self.df.isnull().sum() / len(self.df) * 100).round(2)
        })
        
        print("=== EKSİK DEĞER RAPORU ===")
        print(missing_df)
        
        return missing_df
    
    def impute_categorical_simple(self, columns: List[str]) -> pd.DataFrame:
        """
        Impute categorical columns using most frequent strategy
        
        Args:
            columns (List[str]): List of columns to impute
            
        Returns:
            pd.DataFrame: Dataframe with imputed categorical columns
        """
        print(f"=== KATEGORİK KOLONLAR İÇİN BASIT İMPUTASYON: {columns} ===")
        
        # Create and fit imputer
        cat_imputer = SimpleImputer(strategy='most_frequent')
        self.df[columns] = cat_imputer.fit_transform(self.df[columns])
        
        # Store imputer for later use
        self.imputers['categorical_simple'] = cat_imputer
        
        print(f"{columns} kolonları en sık değer ile dolduruldu")
        return self.df
    
    def impute_constant_value(self, columns: List[str], fill_value: str = 'yok') -> pd.DataFrame:
        """
        Impute columns with constant value
        
        Args:
            columns (List[str]): List of columns to impute
            fill_value (str): Value to fill missing values with
            
        Returns:
            pd.DataFrame: Dataframe with imputed columns
        """
        print(f"=== SABİT DEĞER İLE İMPUTASYON: {columns} ===")
        
        # Create and fit imputer
        text_imputer = SimpleImputer(strategy='constant', fill_value=fill_value)
        self.df[columns] = text_imputer.fit_transform(self.df[columns])
        
        # Store imputer for later use
        self.imputers['constant_value'] = text_imputer
        
        print(f"{columns} kolonları '{fill_value}' ile dolduruldu")
        return self.df
    
    def impute_knn_categorical(self, target_column: str, feature_columns: List[str], 
                              n_neighbors: int = 5) -> pd.DataFrame:
        """
        Impute categorical column using KNN imputation
        
        Args:
            target_column (str): Column to impute
            feature_columns (List[str]): Features to use for KNN
            n_neighbors (int): Number of neighbors for KNN
            
        Returns:
            pd.DataFrame: Dataframe with KNN imputed column
        """
        print(f"=== KNN İMPUTASYON: {target_column} ===")
        
        # Create label encoder for target column
        le_target = LabelEncoder()
        
        # Get unique values for encoding
        target_values = self.df[target_column].dropna().unique()
        le_target.fit(target_values)
        
        # Encode target column
        target_encoded_col = f"{target_column}_encoded"
        self.df[target_encoded_col] = self.df[target_column].map(
            lambda x: le_target.transform([x])[0] if pd.notna(x) and x in le_target.classes_ else np.nan
        )
        
        # Encode feature columns
        encoded_features = []
        for col in feature_columns:
            if col in self.df.columns and self.df[col].dtype == 'object':
                le_feature = LabelEncoder()
                self.df[f"{col}_encoded"] = le_feature.fit_transform(self.df[col])
                encoded_features.append(f"{col}_encoded")
                self.label_encoders[col] = le_feature
            else:
                encoded_features.append(col)
        
        # Apply KNN imputation
        knn_imputer = KNNImputer(n_neighbors=n_neighbors)
        
        # Prepare data for KNN
        knn_data = self.df[encoded_features + [target_encoded_col]].copy()
        knn_imputed = knn_imputer.fit_transform(knn_data)
        
        # Update target column
        self.df[target_encoded_col] = knn_imputed[:, -1]
        
        # Decode back to original values
        self.df[target_column] = self.df[target_encoded_col].map(
            lambda x: le_target.inverse_transform([int(round(x))])[0] if not np.isnan(x) else np.nan
        )
        
        # Store encoders and imputer
        self.label_encoders[target_column] = le_target
        self.imputers[f'knn_{target_column}'] = knn_imputer
        
        print(f"{target_column} KNN imputer ile dolduruldu")
        print(f"Eksik değer sayısı: {self.df[target_column].isnull().sum()}")
        
        return self.df
    
    def clean_categorical_data(self, columns: List[str]) -> pd.DataFrame:
        """
        Clean categorical data by standardizing format
        
        Args:
            columns (List[str]): List of categorical columns to clean
            
        Returns:
            pd.DataFrame: Dataframe with cleaned categorical data
        """
        print("=== KATEGORİK DEĞİŞKENLERİN TEMİZLENMESİ ===")
        
        def clean_categorical_series(series):
            """Clean a categorical series"""
            if series.dtype == 'object':
                # Remove leading/trailing spaces
                series = series.str.strip()
                # Replace multiple spaces with single space
                series = series.str.replace(r'\s+', ' ', regex=True)
                # Title case (first letter uppercase, rest lowercase)
                series = series.str.title()
                # Handle special cases
                series = series.str.replace('Yok', 'Yok')
                series = series.str.replace('Nan', 'Yok')
                series = series.str.replace('None', 'Yok')
            return series
        
        cleaning_results = {}
        
        for col in columns:
            if col in self.df.columns:
                print(f"Temizleniyor: {col}")
                before_count = self.df[col].nunique()
                self.df[col] = clean_categorical_series(self.df[col])
                after_count = self.df[col].nunique()
                
                cleaning_results[col] = {
                    'before': before_count,
                    'after': after_count,
                    'improvement': before_count - after_count
                }
                
                print(f"  Öncesi: {before_count} unique, Sonrası: {after_count} unique")
                
                if before_count != after_count:
                    print(f"  ✅ {before_count - after_count} tutarsızlık düzeltildi!")
        
        self.preprocessing_info['categorical_cleaning'] = cleaning_results
        print("\n=== TEMİZLİK TAMAMLANDI ===")
        
        return self.df
    
    def drop_encoded_columns(self, encoded_columns: List[str]) -> pd.DataFrame:
        """
        Drop temporary encoded columns
        
        Args:
            encoded_columns (List[str]): List of encoded columns to drop
            
        Returns:
            pd.DataFrame: Dataframe with encoded columns removed
        """
        print("=== ENCODE EDİLMİŞ KOLONLARI KALDIRMA ===")
        
        columns_to_drop = [col for col in encoded_columns if col in self.df.columns]
        self.df = self.df.drop(columns=columns_to_drop)
        
        print(f"Kaldırılan kolonlar: {columns_to_drop}")
        return self.df
    
    def get_final_missing_report(self) -> pd.DataFrame:
        """
        Get final missing value report after all preprocessing
        
        Returns:
            pd.DataFrame: Final missing value statistics
        """
        if self.df is None:
            raise ValueError("Dataframe not set. Call set_dataframe() first.")
        
        missing_df_final = pd.DataFrame({
            'Eksik Değer Sayısı': self.df.isnull().sum(),
            'Eksik Değer %': (self.df.isnull().sum() / len(self.df) * 100).round(2)
        })
        
        print("=== FINAL EKSİK DEĞER DURUMU ===")
        print(missing_df_final)
        print(f"\nToplam satır sayısı: {len(self.df)}")
        print(f"Toplam eksik değer sayısı: {self.df.isnull().sum().sum()}")
        
        return missing_df_final
    
    def get_dataframe(self) -> pd.DataFrame:
        """
        Get the preprocessed dataframe
        
        Returns:
            pd.DataFrame: The preprocessed dataset
        """
        if self.df is None:
            raise ValueError("Dataframe not set. Call set_dataframe() first.")
        
        return self.df
    
    def get_preprocessing_info(self) -> Dict[str, Any]:
        """
        Get preprocessing information
        
        Returns:
            Dict[str, Any]: Preprocessing information
        """
        return self.preprocessing_info
