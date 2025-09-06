"""
Ana Pipeline Scripti
Tüm veri ön işleme pipeline'ını orkestre eder
"""

import os
import sys
from typing import Dict, Any
import pandas as pd

# Pipeline dizinini path'e ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import DataLoader
from preprocessor import DataPreprocessor
from encoder import DataEncoder


class MedicalDataPipeline:
    """Tüm ön işleme adımlarını orkestre eden ana pipeline sınıfı"""
    
    def __init__(self, input_file_path: str, output_dir: str = "../data"):
        """
        Pipeline'ı başlatır
        
        Args:
            input_file_path (str): Giriş Excel dosyasının yolu
            output_dir (str): Çıktı dosyaları için dizin
        """
        self.input_file_path = input_file_path  # Giriş dosya yolu
        self.output_dir = output_dir  # Çıktı dizini
        self.data_loader = DataLoader(input_file_path)  # Veri yükleme modülü
        self.preprocessor = DataPreprocessor()  # Ön işleme modülü
        self.encoder = DataEncoder()  # Encoding modülü
        
        # Pipeline konfigürasyonu
        self.config = {
            'label_encoded_columns': ['Cinsiyet', 'KanGrubu', 'Uyruk'],  # LabelEncoder ile encode edilecek kolonlar
            'multilabel_columns': ['KronikHastalik', 'Bolum', 'Tanilar', 'Alerji', 'UygulamaYerleri', 'TedaviAdi'],  # MultiLabelBinarizer ile encode edilecek kolonlar
            'numeric_columns': ['HastaNo', 'Yas', 'TedaviSuresi', 'UygulamaSuresi'],  # Sayısal kolonlar
            'simple_impute_columns': ['Cinsiyet', 'KanGrubu'],  # En sık değer ile doldurulacak kolonlar
            'constant_impute_columns': ['Alerji', 'KronikHastalik'],  # Sabit değer ile doldurulacak kolonlar
            'bolum_impute_columns': ['Bolum'],  # Bolum için imputasyon
            'knn_impute_columns': ['Tanilar', 'UygulamaYerleri'],  # KNN ile doldurulacak kolonlar
            'categorical_clean_columns': ['Cinsiyet', 'KanGrubu', 'Uyruk', 'KronikHastalik', 
                                        'Bolum', 'Alerji', 'Tanilar', 'TedaviAdi', 'UygulamaYerleri']  # Temizlenecek kategorik kolonlar
        }
    
    def run_pipeline(self) -> Dict[str, Any]:
        """
        Run the complete preprocessing pipeline
        
        Returns:
            Dict[str, Any]: Pipeline results and information
        """
        print("=" * 60)
        print("🏥 MEDICAL DATA PREPROCESSING PIPELINE")
        print("=" * 60)
        
        results = {}
        
        try:
            # Step 1: Load Data
            print("\n📊 STEP 1: DATA LOADING")
            print("-" * 30)
            df = self.data_loader.load_data()
            initial_info = self.data_loader.get_initial_info()
            categorical_info = self.data_loader.get_categorical_info()
            results['initial_info'] = initial_info
            results['categorical_info'] = categorical_info
            
            # Step 2: Preprocessing
            print("\n🔧 STEP 2: DATA PREPROCESSING")
            print("-" * 30)
            self.preprocessor.set_dataframe(df)
            
            # Convert duration columns
            self.preprocessor.convert_duration_columns()
            
            # Clean missing values
            self.preprocessor.clean_missing_values()
            
            # Get initial missing value report
            initial_missing = self.preprocessor.get_missing_value_report()
            results['initial_missing'] = initial_missing
            
            # Impute categorical columns with most frequent
            self.preprocessor.impute_categorical_simple(self.config['simple_impute_columns'])
            
            # Impute with constant value
            self.preprocessor.impute_constant_value(self.config['constant_impute_columns'])
            
            # Impute Bolum with most frequent
            self.preprocessor.impute_categorical_simple(self.config['bolum_impute_columns'])
            
            # KNN imputation for Tanilar
            tanilar_features = ['Yas', 'Cinsiyet', 'KanGrubu', 'Uyruk', 'KronikHastalik', 
                              'Bolum', 'Alerji', 'TedaviAdi', 'TedaviSuresi', 'UygulamaSuresi']
            self.preprocessor.impute_knn_categorical('Tanilar', tanilar_features)
            
            # KNN imputation for UygulamaYerleri
            uygulama_features = ['Yas', 'Cinsiyet', 'KanGrubu', 'Uyruk', 'KronikHastalik', 
                               'Bolum', 'Alerji', 'TedaviAdi', 'TedaviSuresi', 'UygulamaSuresi', 'Tanilar']
            self.preprocessor.impute_knn_categorical('UygulamaYerleri', uygulama_features)
            
            # Clean categorical data
            self.preprocessor.clean_categorical_data(self.config['categorical_clean_columns'])
            
            # Drop temporary encoded columns
            encoded_columns = ['Tanilar_encoded', 'UygulamaYerleri_encoded', 'Cinsiyet_encoded', 
                             'KanGrubu_encoded', 'Uyruk_encoded', 'KronikHastalik_encoded', 
                             'Bolum_encoded', 'Alerji_encoded', 'TedaviAdi_encoded']
            self.preprocessor.drop_encoded_columns(encoded_columns)
            
            # Get final missing value report
            final_missing = self.preprocessor.get_final_missing_report()
            results['final_missing'] = final_missing
            
            # Get preprocessed dataframe
            df_preprocessed = self.preprocessor.get_dataframe()
            preprocessing_info = self.preprocessor.get_preprocessing_info()
            results['preprocessing_info'] = preprocessing_info
            
            # Step 3: Encoding
            print("\n🏷️ STEP 3: DATA ENCODING")
            print("-" * 30)
            self.encoder.set_dataframe(df_preprocessed)
            
            # Analyze multilabel structures
            multilabel_analysis = self.encoder.analyze_multilabel_structures(self.config['multilabel_columns'])
            results['multilabel_analysis'] = multilabel_analysis
            
            # Apply multilabel encoding
            self.encoder.apply_multilabel_encoding(self.config['multilabel_columns'])
            
            # Apply label encoding
            self.encoder.apply_label_encoding(self.config['label_encoded_columns'])
            
            # Create final dataset
            df_final = self.encoder.create_final_dataset(
                self.config['label_encoded_columns'],
                self.config['multilabel_columns'],
                self.config['numeric_columns'],
                drop_id_column=True
            )
            
            # Step 4: Save Results
            print("\n💾 STEP 4: SAVING RESULTS")
            print("-" * 30)
            
            # Ensure output directory exists
            os.makedirs(self.output_dir, exist_ok=True)
            
            # Save final dataset
            output_path = os.path.join(self.output_dir, "modüler_pipeline.csv")
            self.encoder.save_dataset(df_final, output_path)
            
            # Save encoders
            self.encoder.save_encoders(self.output_dir)
            
            # Get encoding info
            encoding_info = self.encoder.get_encoding_info()
            results['encoding_info'] = encoding_info
            
            # Final results
            results['final_dataset'] = df_final
            results['final_shape'] = df_final.shape
            results['output_path'] = output_path
            
            print("\n" + "=" * 60)
            print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
            print("=" * 60)
            
            return results
            
        except Exception as e:
            print(f"\n❌ PIPELINE FAILED: {str(e)}")
            raise e
    
    def get_pipeline_summary(self, results: Dict[str, Any]) -> None:
        """
        Print pipeline summary
        
        Args:
            results (Dict[str, Any]): Pipeline results
        """
        print("\n" + "=" * 60)
        print("📋 PIPELINE SUMMARY")
        print("=" * 60)
        
        print(f"📊 Initial Data Shape: {results['initial_info']['shape']}")
        print(f"📊 Final Data Shape: {results['final_shape']}")
        print(f"💾 Output File: {results['output_path']}")
        
        if 'preprocessing_info' in results and 'categorical_cleaning' in results['preprocessing_info']:
            cleaning_info = results['preprocessing_info']['categorical_cleaning']
            total_improvements = sum(info['improvement'] for info in cleaning_info.values())
            print(f"🧹 Categorical Cleaning: {total_improvements} inconsistencies fixed")
        
        if 'encoding_info' in results and 'feature_categories' in results['encoding_info']:
            categories = results['encoding_info']['feature_categories']
            print(f"🏷️ Label Encoded Features: {len(categories['label_encoded'])}")
            print(f"🏷️ MultiLabel Binary Features: {len(categories['multilabel'])}")
            print(f"📈 Numeric Features: {len(categories['numeric'])}")
        
        print("=" * 60)


def main():
    """Main function to run the pipeline"""
    # Configuration
    input_file = "../data/Talent_Academy_Case_DT_2025.xlsx"
    output_directory = "../data"
    
    # Create and run pipeline
    pipeline = MedicalDataPipeline(input_file, output_directory)
    results = pipeline.run_pipeline()
    
    # Print summary
    pipeline.get_pipeline_summary(results)
    
    return results


if __name__ == "__main__":
    main()
