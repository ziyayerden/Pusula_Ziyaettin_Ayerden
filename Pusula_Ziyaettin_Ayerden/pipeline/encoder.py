"""
Encoding Modülü
LabelEncoder ve MultiLabelBinarizer dahil olmak üzere
encoding operasyonlarını yönetir
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from typing import Dict, List, Any, Tuple
import pickle


class DataEncoder:
    """Veri encoding operasyonlarını yöneten sınıf"""
    
    def __init__(self):
        """DataEncoder'ı başlatır"""
        self.df = None  # Encode edilecek veri çerçevesi
        self.label_encoders = {}  # LabelEncoder'lar
        self.multilabel_encoders = {}  # MultiLabelBinarizer'lar
        self.encoding_info = {}  # Encoding bilgileri
    
    def set_dataframe(self, df: pd.DataFrame) -> None:
        """
        Set the dataframe to encode
        
        Args:
            df (pd.DataFrame): Input dataframe
        """
        self.df = df.copy()
    
    def analyze_multilabel_structures(self, columns: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Analyze multilabel structures in specified columns
        
        Args:
            columns (List[str]): List of columns to analyze
            
        Returns:
            Dict[str, Dict[str, Any]]: Analysis results for each column
        """
        print("=== VİRGÜLLÜ YAPILARI ANALİZ ETME ===")
        
        analysis_results = {}
        
        for col in columns:
            if col not in self.df.columns:
                continue
                
            print(f"\n--- {col} Analizi ---")
            
            # Find comma-containing values
            comma_values = self.df[col].str.contains(',', na=False)
            comma_count = comma_values.sum()
            total_count = self.df[col].notna().sum()
            
            # Calculate comma distribution
            comma_counts = self.df[col].str.count(',').fillna(0)
            comma_distribution = comma_counts.value_counts().sort_index()
            
            analysis_results[col] = {
                'total_values': total_count,
                'comma_count': comma_count,
                'comma_ratio': comma_count / total_count * 100 if total_count > 0 else 0,
                'comma_distribution': comma_distribution.to_dict(),
                'examples': self.df[self.df[col].str.contains(',', na=False)][col].head(3).tolist()
            }
            
            print(f"Toplam değer sayısı: {total_count}")
            print(f"Virgül içeren değer sayısı: {comma_count}")
            print(f"Virgül oranı: {comma_count/total_count*100:.1f}%")
            
            if comma_count > 0:
                print("Virgüllü örnekler:")
                for i, example in enumerate(analysis_results[col]['examples'], 1):
                    print(f"  {i}. {example}")
                
                print(f"Virgül sayısı dağılımı:")
                print(comma_distribution.head(5))
        
        self.encoding_info['multilabel_analysis'] = analysis_results
        return analysis_results
    
    def apply_multilabel_encoding(self, columns: List[str]) -> pd.DataFrame:
        """
        Apply MultiLabelBinarizer to specified columns
        
        Args:
            columns (List[str]): List of columns to encode with MultiLabelBinarizer
            
        Returns:
            pd.DataFrame: Dataframe with multilabel encoded columns
        """
        print("=== MULTILABELBINARIZER UYGULAMASI ===")
        
        for col in columns:
            if col not in self.df.columns:
                continue
                
            print(f"\n--- {col} için MultiLabelBinarizer ---")
            
            # Function to split comma-separated values
            def split_comma_separated(value):
                if pd.isna(value) or value == 'yok':
                    return []
                # Split by comma and clean spaces
                return [item.strip() for item in str(value).split(',') if item.strip()]
            
            # Convert column to list format
            multilabel_data = self.df[col].apply(split_comma_separated)
            
            # Create and fit MultiLabelBinarizer
            mlb = MultiLabelBinarizer()
            encoded_data = mlb.fit_transform(multilabel_data)
            
            # Create new column names
            feature_names = [f"{col}_{label}" for label in mlb.classes_]
            
            # Create DataFrame for encoded data
            encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=self.df.index)
            
            # Add to main dataframe
            self.df = pd.concat([self.df, encoded_df], axis=1)
            
            # Store encoder
            self.multilabel_encoders[col] = mlb
            
            # Show results
            print(f"Özgün unique değer sayısı: {self.df[col].nunique()}")
            print(f"Yeni binary sütun sayısı: {len(feature_names)}")
            print(f"Toplam unique label sayısı: {len(mlb.classes_)}")
            print(f"İlk 5 label: {list(mlb.classes_[:5])}")
        
        print(f"\nMultiLabelBinarizer uygulandı.")
        print(f"Yeni veri boyutu: {self.df.shape}")
        print(f"Yeni sütun sayısı: {self.df.shape[1]}")
        
        return self.df
    
    def apply_label_encoding(self, columns: List[str]) -> pd.DataFrame:
        """
        Apply LabelEncoder to specified columns
        
        Args:
            columns (List[str]): List of columns to encode with LabelEncoder
            
        Returns:
            pd.DataFrame: Dataframe with label encoded columns
        """
        print("=== DOĞRU ENCODING YAKLAŞIMINI UYGULAMA ===")
        
        for col in columns:
            if col not in self.df.columns:
                continue
                
            print(f"\n--- {col} için LabelEncoder ---")
            
            # Create and fit LabelEncoder
            le = LabelEncoder()
            self.df[f'{col}_encoded'] = le.fit_transform(self.df[col])
            
            # Store encoder
            self.label_encoders[col] = le
            
            # Show mapping
            mapping = dict(zip(le.classes_, le.transform(le.classes_)))
            print(f"Mapping: {mapping}")
        
        return self.df
    
    def create_final_dataset(self, label_encoded_columns: List[str], 
                           multilabel_columns: List[str], 
                           numeric_columns: List[str],
                           drop_id_column: bool = True) -> pd.DataFrame:
        """
        Create final ML-ready dataset
        
        Args:
            label_encoded_columns (List[str]): Columns that were label encoded
            multilabel_columns (List[str]): Columns that were multilabel encoded
            numeric_columns (List[str]): Numeric columns to keep
            drop_id_column (bool): Whether to drop ID column (HastaNo)
            
        Returns:
            pd.DataFrame: Final ML-ready dataset
        """
        print("=== FINAL ML-READY VERİ SETİ OLUŞTURMA ===")
        
        # Create final dataset
        df_final = self.df.copy()
        
        # Drop original categorical columns (keep encoded versions)
        cols_to_drop = label_encoded_columns + multilabel_columns
        df_final = df_final.drop(columns=cols_to_drop)
        
        # Drop ID column if requested
        if drop_id_column and 'HastaNo' in df_final.columns:
            df_final = df_final.drop(columns=['HastaNo'])
        
        print(f"Final ML-ready veri seti boyutu: {df_final.shape}")
        print(f"Toplam özellik sayısı: {df_final.shape[1]}")
        
        # Analyze data types
        print(f"\nVeri tipleri:")
        print(df_final.dtypes.value_counts())
        
        # Check for missing values
        print(f"\nEksik değer kontrolü:")
        missing_values = df_final.isnull().sum()
        if missing_values.sum() == 0:
            print("✅ Hiç eksik değer yok!")
        else:
            print("❌ Eksik değerler var:")
            print(missing_values[missing_values > 0])
        
        # Analyze feature categories
        self._analyze_feature_categories(df_final, label_encoded_columns, 
                                       multilabel_columns, numeric_columns)
        
        return df_final
    
    def _analyze_feature_categories(self, df: pd.DataFrame, 
                                  label_encoded_columns: List[str],
                                  multilabel_columns: List[str], 
                                  numeric_columns: List[str]) -> None:
        """
        Analyze feature categories in the final dataset
        
        Args:
            df (pd.DataFrame): Final dataset
            label_encoded_columns (List[str]): Label encoded columns
            multilabel_columns (List[str]): Multilabel columns
            numeric_columns (List[str]): Numeric columns
        """
        print(f"\n=== ÖZELLİK KATEGORİLERİ ===")
        
        label_encoded_features = [col for col in df.columns if col.endswith('_encoded')]
        multilabel_features = [col for col in df.columns if any(x in col for x in multilabel_columns)]
        numeric_features = [col for col in df.columns if col in numeric_columns]
        
        print(f"Label encoded özellikler ({len(label_encoded_features)}): {label_encoded_features}")
        print(f"MultiLabel binary özellikler ({len(multilabel_features)}): İlk 5 - {multilabel_features[:5]}")
        print(f"Sayısal özellikler ({len(numeric_features)}): {numeric_features}")
        
        # Store encoding info
        self.encoding_info['feature_categories'] = {
            'label_encoded': label_encoded_features,
            'multilabel': multilabel_features,
            'numeric': numeric_features
        }
    
    def save_encoders(self, output_dir: str) -> None:
        """
        Save encoders to files
        
        Args:
            output_dir (str): Directory to save encoder files
        """
        print("=== ENCODER'LARI KAYDETME ===")
        
        # Save LabelEncoders
        if self.label_encoders:
            label_encoder_path = f"{output_dir}/label_encoders_final.pkl"
            with open(label_encoder_path, 'wb') as f:
                pickle.dump(self.label_encoders, f)
            print(f"✅ LabelEncoder'lar kaydedildi: {label_encoder_path}")
        
        # Save MultiLabelBinarizers
        if self.multilabel_encoders:
            multilabel_encoder_path = f"{output_dir}/multilabel_encoders.pkl"
            with open(multilabel_encoder_path, 'wb') as f:
                pickle.dump(self.multilabel_encoders, f)
            print(f"✅ MultiLabelBinarizer'lar kaydedildi: {multilabel_encoder_path}")
    
    def save_dataset(self, df: pd.DataFrame, output_path: str) -> None:
        """
        Save final dataset to CSV
        
        Args:
            df (pd.DataFrame): Final dataset to save
            output_path (str): Path to save the dataset
        """
        print("=== VERİ SETİNİ KAYDETME ===")
        
        df.to_csv(output_path, index=False)
        print(f"✅ ML-ready veri seti kaydedildi: {output_path}")
        
        # Print final summary
        print(f"\n=== FINAL ÖZET ===")
        print(f"📊 Veri boyutu: {df.shape[0]} satır x {df.shape[1]} sütun")
        
        if 'feature_categories' in self.encoding_info:
            categories = self.encoding_info['feature_categories']
            print(f"🔢 Label encoded özellikler: {len(categories['label_encoded'])}")
            print(f"🏷️ MultiLabel binary özellikler: {len(categories['multilabel'])}")
            print(f"📈 Sayısal özellikler: {len(categories['numeric'])}")
        
        print(f"💾 Bellek kullanımı: {round(df.memory_usage(deep=True).sum() / 1024**2, 2)} MB")
        print(f"✅ Eksik değer: {df.isnull().sum().sum()}")
        print(f"\n🎯 Makine öğrenmesi için tamamen hazır!")
        print(f"   Bu veri seti virgüllü yapıları doğru şekilde encode eder")
        print(f"   ve tüm ML algoritmaları ile kullanılabilir.")
    
    def get_dataframe(self) -> pd.DataFrame:
        """
        Get the encoded dataframe
        
        Returns:
            pd.DataFrame: The encoded dataset
        """
        if self.df is None:
            raise ValueError("Dataframe not set. Call set_dataframe() first.")
        
        return self.df
    
    def get_encoding_info(self) -> Dict[str, Any]:
        """
        Get encoding information
        
        Returns:
            Dict[str, Any]: Encoding information
        """
        return self.encoding_info
