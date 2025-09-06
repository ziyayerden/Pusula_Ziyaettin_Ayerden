"""
Pipeline Kullanım Örnekleri
===========================

Bu dosya, Medical Data Pipeline'ının nasıl kullanılacağını
gösteren örnekler içerir.
"""

import sys
from pathlib import Path

# src klasörünü Python path'ine ekle
sys.path.append(str(Path(__file__).parent / "src"))

from src import MedicalDataPipeline, DataLoader, Preprocessor, FeatureEncoder
from src.config import create_directories
import pandas as pd


def example_1_basic_usage():
    """Temel kullanım örneği."""
    print("=" * 60)
    print("📚 ÖRNEK 1: TEMEL KULLANIM")
    print("=" * 60)
    
    # Pipeline'ı başlat
    pipeline = MedicalDataPipeline()
    
    # Pipeline'ı çalıştır
    df_ml_ready = pipeline.fit_transform()
    
    # Raporu yazdır
    pipeline.print_pipeline_report()
    
    # Veri bilgilerini al
    data_info = pipeline.get_data_info()
    print(f"\n📊 Veri seti bilgileri:")
    for key, value in data_info.items():
        print(f"   • {key}: {value}")
    
    return pipeline, df_ml_ready


def example_2_custom_config():
    """Özel konfigürasyon ile kullanım örneği."""
    print("\n" + "=" * 60)
    print("📚 ÖRNEK 2: ÖZEL KONFİGÜRASYON")
    print("=" * 60)
    
    # Özel konfigürasyon
    custom_config = {
        "dataset": {
            "target_column": "TedaviSuresi",
            "id_column": "HastaNo",
            "numeric_columns": ["Yas", "TedaviSuresi", "UygulamaSuresi"],
            "categorical_columns": ["Cinsiyet", "KanGrubu", "Uyruk"],
            "multilabel_columns": ["KronikHastalik", "Bolum", "Tanilar", "Alerji", "UygulamaYerleri", "TedaviAdi"]
        },
        "preprocessing": {
            "missing_value_strategies": {
                "Cinsiyet": "most_frequent",
                "KanGrubu": "most_frequent",
                "Bolum": "most_frequent",
                "Alerji": "constant",
                "KronikHastalik": "constant",
                "Tanilar": "knn",
                "UygulamaYerleri": "knn"
            },
            "constant_fill_values": {
                "Alerji": "yok",
                "KronikHastalik": "yok"
            },
            "knn_imputer": {
                "n_neighbors": 3,  # Daha az komşu
                "features_for_knn": ["Yas", "Cinsiyet", "KanGrubu", "Uyruk", "KronikHastalik", "Bolum", "Alerji", "TedaviAdi", "TedaviSuresi", "UygulamaSuresi"]
            }
        },
        "encoding": {
            "label_encoder_columns": ["Cinsiyet", "KanGrubu", "Uyruk"],
            "multilabel_encoder_columns": ["KronikHastalik", "Bolum", "Tanilar", "Alerji", "UygulamaYerleri", "TedaviAdi"],
            "scaling_method": "minmax",  # MinMax scaling
            "remove_id_column": True
        }
    }
    
    # Pipeline'ı özel konfigürasyon ile başlat
    pipeline = MedicalDataPipeline(config=custom_config)
    
    # Pipeline'ı çalıştır
    df_ml_ready = pipeline.fit_transform()
    
    # Özet bilgileri
    summary = pipeline.get_pipeline_summary()
    print(f"\n📊 Pipeline özeti:")
    print(f"   • Final boyut: {summary['general']['final_shape']}")
    print(f"   • Feature sayısı: {summary['encoding']['total_features']}")
    print(f"   • Süre: {summary['general']['duration_seconds']:.2f} saniye")
    
    return pipeline, df_ml_ready


def example_3_individual_components():
    """Bireysel bileşenlerle kullanım örneği."""
    print("\n" + "=" * 60)
    print("📚 ÖRNEK 3: BİREYSEL BİLEŞENLER")
    print("=" * 60)
    
    # 1. DataLoader
    print("📁 DataLoader kullanımı:")
    loader = DataLoader()
    df = loader.load_data()
    df = loader.basic_cleaning()
    
    # Veri bilgileri
    info = loader.get_data_info()
    print(f"   • Veri boyutu: {info['shape']}")
    print(f"   • Eksik değer: {info['missing_values']}")
    
    # 2. Preprocessor
    print("\n🔧 Preprocessor kullanımı:")
    preprocessor = Preprocessor()
    df_processed = preprocessor.fit_transform(df)
    
    # Preprocessing özeti
    preprocessing_summary = preprocessor.get_preprocessing_summary()
    print(f"   • Final boyut: {preprocessing_summary['final_shape']}")
    print(f"   • Eksik değer sonrası: {preprocessing_summary['missing_values_after']}")
    
    # 3. FeatureEncoder
    print("\n🏷️ FeatureEncoder kullanımı:")
    encoder = FeatureEncoder()
    df_encoded = encoder.fit_transform(df_processed)
    
    # Encoding özeti
    encoding_summary = encoder.get_encoding_summary()
    print(f"   • Toplam feature: {encoding_summary['total_features']}")
    print(f"   • Label encoded: {encoding_summary['label_encoded_features']}")
    print(f"   • Multilabel binary: {encoding_summary['multilabel_binary_features']}")
    
    return df_encoded


def example_4_transform_new_data():
    """Yeni veri dönüştürme örneği."""
    print("\n" + "=" * 60)
    print("📚 ÖRNEK 4: YENİ VERİ DÖNÜŞTÜRME")
    print("=" * 60)
    
    # Önce pipeline'ı fit et
    pipeline = MedicalDataPipeline()
    df_ml_ready = pipeline.fit_transform(save_output=False)
    
    # Yeni veri oluştur (örnek)
    new_data = pd.DataFrame({
        'HastaNo': [999999, 999998],
        'Yas': [45, 60],
        'Cinsiyet': ['Kadın', 'Erkek'],
        'KanGrubu': ['A Rh+', 'B Rh-'],
        'Uyruk': ['Türkiye', 'Türkiye'],
        'KronikHastalik': ['Diyabet', 'yok'],
        'Bolum': ['Fiziksel Tıp Ve Rehabilitasyon,Solunum Merkezi', 'Ortopedi Ve Travmatoloji'],
        'Alerji': ['Polen', 'yok'],
        'Tanilar': ['Omuzun Darbe Sendromu', 'Dorsalji, Diğer, Lumbosakral Bölge'],
        'TedaviAdi': ['Fizik Tedavi', 'Masaj'],
        'TedaviSuresi': [15.0, 10.0],
        'UygulamaYerleri': ['Omuz', 'Bel'],
        'UygulamaSuresi': [20.0, 15.0]
    })
    
    print(f"📊 Yeni veri boyutu: {new_data.shape}")
    print(f"📊 Yeni veri sütunları: {list(new_data.columns)}")
    
    # Yeni veriyi dönüştür
    new_data_transformed = pipeline.transform(new_data)
    
    print(f"📊 Dönüştürülmüş veri boyutu: {new_data_transformed.shape}")
    print(f"📊 Dönüştürülmüş veri sütunları: {list(new_data_transformed.columns)}")
    
    return new_data_transformed


def example_5_validation_and_metrics():
    """Validasyon ve metrikler örneği."""
    print("\n" + "=" * 60)
    print("📚 ÖRNEK 5: VALİDASYON VE METRİKLER")
    print("=" * 60)
    
    # Pipeline'ı çalıştır
    pipeline = MedicalDataPipeline()
    df_ml_ready = pipeline.fit_transform()
    
    # Validasyon
    validation = pipeline.validate_pipeline()
    print("✅ Validasyon sonuçları:")
    for key, value in validation.items():
        status = "✅" if value else "❌"
        print(f"   {status} {key}: {value}")
    
    # Pipeline metrikleri
    metrics = pipeline.get_pipeline_summary()
    print(f"\n📊 Pipeline metrikleri:")
    print(f"   • Toplam süre: {metrics['general']['duration_seconds']:.2f} saniye")
    print(f"   • Final boyut: {metrics['general']['final_shape']}")
    print(f"   • Bellek kullanımı: {metrics['general']['final_memory_usage_mb']} MB")
    print(f"   • Feature sayısı: {metrics['encoding']['total_features']}")
    
    # Feature importance bilgileri
    feature_info = pipeline.get_feature_importance_info()
    print(f"\n🏷️ Feature bilgileri:")
    for key, value in feature_info.items():
        if isinstance(value, dict):
            print(f"   • {key}: {len(value)} mapping")
        elif isinstance(value, list):
            print(f"   • {key}: {len(value)} class")
        else:
            print(f"   • {key}: {value}")


def main():
    """Ana fonksiyon - tüm örnekleri çalıştırır."""
    print("🏥 MEDICAL DATA PIPELINE KULLANIM ÖRNEKLERİ")
    print("=" * 60)
    
    # Gerekli klasörleri oluştur
    create_directories()
    
    try:
        # Örnek 1: Temel kullanım
        pipeline1, df1 = example_1_basic_usage()
        
        # Örnek 2: Özel konfigürasyon
        pipeline2, df2 = example_2_custom_config()
        
        # Örnek 3: Bireysel bileşenler
        df3 = example_3_individual_components()
        
        # Örnek 4: Yeni veri dönüştürme
        df4 = example_4_transform_new_data()
        
        # Örnek 5: Validasyon ve metrikler
        example_5_validation_and_metrics()
        
        print("\n" + "=" * 60)
        print("🎉 TÜM ÖRNEKLER BAŞARIYLA TAMAMLANDI!")
        print("=" * 60)
        
        # Özet
        print(f"\n📊 ÖZET:")
        print(f"   • Örnek 1 - Temel kullanım: {df1.shape}")
        print(f"   • Örnek 2 - Özel konfigürasyon: {df2.shape}")
        print(f"   • Örnek 3 - Bireysel bileşenler: {df3.shape}")
        print(f"   • Örnek 4 - Yeni veri dönüştürme: {df4.shape}")
        
    except Exception as e:
        print(f"❌ Hata oluştu: {str(e)}")
        raise


if __name__ == "__main__":
    main()
