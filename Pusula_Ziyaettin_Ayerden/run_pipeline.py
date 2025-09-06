#!/usr/bin/env python3
"""
Tıbbi veri ön işleme pipeline'ını çalıştırmak için basit script
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
import pickle
import os

def run_simple_pipeline():
    """Pipeline'ın basitleştirilmiş versiyonunu çalıştırır"""
    
    print("🏥 TIBBİ VERİ ÖN İŞLEME PIPELINE'I")
    print("=" * 50)
    
    # Adım 1: Veri Yükleme
    print("\n📊 ADIM 1: VERİ YÜKLEME")
    print("-" * 30)
    
    file_path = "data/Talent_Academy_Case_DT_2025.xlsx"
    df = pd.read_excel(file_path)  # Excel dosyasını yükle
    print(f"Veri yüklendi: {df.shape[0]} satır x {df.shape[1]} sütun")
    
    # Step 2: Convert duration columns
    print("\n🔧 STEP 2: DURATION CONVERSION")
    print("-" * 30)
    
    df['TedaviSuresi'] = df['TedaviSuresi'].str.extract('(\d+)').astype(float)
    df['UygulamaSuresi'] = df['UygulamaSuresi'].str.extract('(\d+)').astype(float)
    print("TedaviSuresi ve UygulamaSuresi sayısal hale çevrildi")
    
    # Step 3: Clean missing values
    print("\n🧹 STEP 3: MISSING VALUE CLEANING")
    print("-" * 30)
    
    df = df.replace(["", " ", "nan", "NaN", "None"], pd.NA)
    print("Eksik değer temsilleri pandas NA ile değiştirildi")
    
    # Show missing values
    missing_df = pd.DataFrame({
        'Eksik Değer Sayısı': df.isnull().sum(),
        'Eksik Değer %': (df.isnull().sum() / len(df) * 100).round(2)
    })
    print("Eksik değer raporu:")
    print(missing_df)
    
    # Step 4: Impute categorical columns
    print("\n🔧 STEP 4: CATEGORICAL IMPUTATION")
    print("-" * 30)
    
    # Cinsiyet and KanGrubu with most frequent
    cat_imputer = SimpleImputer(strategy='most_frequent')
    df[['Cinsiyet', 'KanGrubu']] = cat_imputer.fit_transform(df[['Cinsiyet', 'KanGrubu']])
    print("Cinsiyet ve KanGrubu en sık değer ile dolduruldu")
    
    # Alerji and KronikHastalik with 'yok'
    text_imputer = SimpleImputer(strategy='constant', fill_value='yok')
    df[['Alerji', 'KronikHastalik']] = text_imputer.fit_transform(df[['Alerji', 'KronikHastalik']])
    print("Alerji ve KronikHastalik 'yok' ile dolduruldu")
    
    # Bolum with most frequent
    bolum_imputer = SimpleImputer(strategy='most_frequent')
    df[['Bolum']] = bolum_imputer.fit_transform(df[['Bolum']])
    print("Bolum en sık değer ile dolduruldu")
    
    # Step 5: KNN Imputation for Tanilar
    print("\n🔧 STEP 5: KNN IMPUTATION - TANILAR")
    print("-" * 30)
    
    # Encode Tanilar
    le_tanilar = LabelEncoder()
    tanilar_values = df['Tanilar'].dropna().unique()
    le_tanilar.fit(tanilar_values)
    df['Tanilar_encoded'] = df['Tanilar'].map(
        lambda x: le_tanilar.transform([x])[0] if pd.notna(x) and x in le_tanilar.classes_ else np.nan
    )
    
    # Encode features for KNN
    features_for_knn = ['Yas', 'Cinsiyet', 'KanGrubu', 'Uyruk', 'KronikHastalik', 'Bolum', 'Alerji', 'TedaviAdi', 'TedaviSuresi', 'UygulamaSuresi']
    
    le_cinsiyet = LabelEncoder()
    le_kangrubu = LabelEncoder()
    le_uyruk = LabelEncoder()
    le_kronik = LabelEncoder()
    le_bolum = LabelEncoder()
    le_alerji = LabelEncoder()
    le_tedavi = LabelEncoder()
    
    df['Cinsiyet_encoded'] = le_cinsiyet.fit_transform(df['Cinsiyet'])
    df['KanGrubu_encoded'] = le_kangrubu.fit_transform(df['KanGrubu'])
    df['Uyruk_encoded'] = le_uyruk.fit_transform(df['Uyruk'])
    df['KronikHastalik_encoded'] = le_kronik.fit_transform(df['KronikHastalik'])
    df['Bolum_encoded'] = le_bolum.fit_transform(df['Bolum'])
    df['Alerji_encoded'] = le_alerji.fit_transform(df['Alerji'])
    df['TedaviAdi_encoded'] = le_tedavi.fit_transform(df['TedaviAdi'])
    
    # Apply KNN
    knn_features = ['Yas', 'Cinsiyet_encoded', 'KanGrubu_encoded', 'Uyruk_encoded', 
                    'KronikHastalik_encoded', 'Bolum_encoded', 'Alerji_encoded', 
                    'TedaviAdi_encoded', 'TedaviSuresi', 'UygulamaSuresi']
    
    knn_imputer = KNNImputer(n_neighbors=5)
    df_knn = df[knn_features + ['Tanilar_encoded']].copy()
    df_knn_imputed = knn_imputer.fit_transform(df_knn)
    
    df['Tanilar_encoded'] = df_knn_imputed[:, -1]
    df['Tanilar'] = df['Tanilar_encoded'].map(
        lambda x: le_tanilar.inverse_transform([int(round(x))])[0] if not np.isnan(x) else np.nan
    )
    
    print("Tanilar KNN imputer ile dolduruldu")
    print(f"Eksik değer sayısı: {df['Tanilar'].isnull().sum()}")
    
    # Step 6: KNN Imputation for UygulamaYerleri
    print("\n🔧 STEP 6: KNN IMPUTATION - UYGULAMAYERLERI")
    print("-" * 30)
    
    # Encode UygulamaYerleri
    le_uygulama = LabelEncoder()
    uygulama_values = df['UygulamaYerleri'].dropna().unique()
    le_uygulama.fit(uygulama_values)
    df['UygulamaYerleri_encoded'] = df['UygulamaYerleri'].map(
        lambda x: le_uygulama.transform([x])[0] if pd.notna(x) and x in le_uygulama.classes_ else np.nan
    )
    
    # Apply KNN
    knn_features_uygulama = ['Yas', 'Cinsiyet_encoded', 'KanGrubu_encoded', 'Uyruk_encoded', 
                             'KronikHastalik_encoded', 'Bolum_encoded', 'Alerji_encoded', 
                             'TedaviAdi_encoded', 'TedaviSuresi', 'UygulamaSuresi', 'Tanilar_encoded']
    
    knn_imputer_uygulama = KNNImputer(n_neighbors=5)
    df_knn_uygulama = df[knn_features_uygulama + ['UygulamaYerleri_encoded']].copy()
    df_knn_uygulama_imputed = knn_imputer_uygulama.fit_transform(df_knn_uygulama)
    
    df['UygulamaYerleri_encoded'] = df_knn_uygulama_imputed[:, -1]
    df['UygulamaYerleri'] = df['UygulamaYerleri_encoded'].map(
        lambda x: le_uygulama.inverse_transform([int(round(x))])[0] if not np.isnan(x) else np.nan
    )
    
    print("UygulamaYerleri KNN imputer ile dolduruldu")
    print(f"Eksik değer sayısı: {df['UygulamaYerleri'].isnull().sum()}")
    
    # Step 7: Clean categorical data
    print("\n🧹 STEP 7: CATEGORICAL CLEANING")
    print("-" * 30)
    
    categorical_columns = ['Cinsiyet', 'KanGrubu', 'Uyruk', 'KronikHastalik', 'Bolum', 'Alerji', 'Tanilar', 'TedaviAdi', 'UygulamaYerleri']
    
    def clean_categorical_data(series):
        if series.dtype == 'object':
            series = series.str.strip()
            series = series.str.replace(r'\s+', ' ', regex=True)
            series = series.str.title()
            series = series.str.replace('Yok', 'Yok')
            series = series.str.replace('Nan', 'Yok')
            series = series.str.replace('None', 'Yok')
        return series
    
    for col in categorical_columns:
        if col in df.columns:
            before_count = df[col].nunique()
            df[col] = clean_categorical_data(df[col])
            after_count = df[col].nunique()
            if before_count != after_count:
                print(f"{col}: {before_count - after_count} tutarsızlık düzeltildi")
    
    # Step 8: Drop encoded columns
    print("\n🗑️ STEP 8: CLEANUP")
    print("-" * 30)
    
    columns_to_drop = ['Tanilar_encoded', 'UygulamaYerleri_encoded', 'Cinsiyet_encoded', 
                       'KanGrubu_encoded', 'Uyruk_encoded', 'KronikHastalik_encoded', 
                       'Bolum_encoded', 'Alerji_encoded', 'TedaviAdi_encoded']
    
    df = df.drop(columns=columns_to_drop)
    print("Geçici encoded kolonlar kaldırıldı")
    
    # Final missing value check
    missing_df_final = pd.DataFrame({
        'Eksik Değer Sayısı': df.isnull().sum(),
        'Eksik Değer %': (df.isnull().sum() / len(df) * 100).round(2)
    })
    
    print("\n=== FINAL EKSİK DEĞER DURUMU ===")
    print(missing_df_final)
    print(f"\nToplam satır sayısı: {len(df)}")
    print(f"Toplam eksik değer sayısı: {df.isnull().sum().sum()}")
    
    # Step 9: Multilabel Encoding
    print("\n🏷️ STEP 9: MULTILABEL ENCODING")
    print("-" * 30)
    
    multilabel_columns = ['KronikHastalik', 'Bolum', 'Tanilar', 'Alerji', 'UygulamaYerleri', 'TedaviAdi']
    multilabel_encoders = {}
    
    for col in multilabel_columns:
        print(f"\n--- {col} için MultiLabelBinarizer ---")
        
        def split_comma_separated(value):
            if pd.isna(value) or value == 'yok':
                return []
            return [item.strip() for item in str(value).split(',') if item.strip()]
        
        multilabel_data = df[col].apply(split_comma_separated)
        mlb = MultiLabelBinarizer()
        encoded_data = mlb.fit_transform(multilabel_data)
        
        feature_names = [f"{col}_{label}" for label in mlb.classes_]
        encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=df.index)
        
        df = pd.concat([df, encoded_df], axis=1)
        multilabel_encoders[col] = mlb
        
        print(f"Özgün unique değer sayısı: {df[col].nunique()}")
        print(f"Yeni binary sütun sayısı: {len(feature_names)}")
        print(f"Toplam unique label sayısı: {len(mlb.classes_)}")
    
    # Step 10: Label Encoding
    print("\n🏷️ STEP 10: LABEL ENCODING")
    print("-" * 30)
    
    label_encoder_columns = ['Cinsiyet', 'KanGrubu', 'Uyruk']
    label_encoders_final = {}
    
    for col in label_encoder_columns:
        print(f"\n--- {col} için LabelEncoder ---")
        
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col])
        label_encoders_final[col] = le
        
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        print(f"Mapping: {mapping}")
    
    # Step 11: Create Final Dataset
    print("\n📊 STEP 11: FINAL DATASET CREATION")
    print("-" * 30)
    
    # Drop original categorical columns
    cols_to_drop = label_encoder_columns + multilabel_columns
    df_final = df.drop(columns=cols_to_drop)
    
    # Drop HastaNo (ID column)
    if 'HastaNo' in df_final.columns:
        df_final = df_final.drop(columns=['HastaNo'])
    
    print(f"Final ML-ready veri seti boyutu: {df_final.shape}")
    print(f"Toplam özellik sayısı: {df_final.shape[1]}")
    
    # Analyze feature categories
    label_encoded_features = [col for col in df_final.columns if col.endswith('_encoded')]
    multilabel_features = [col for col in df_final.columns if any(x in col for x in multilabel_columns)]
    numeric_features = [col for col in df_final.columns if col in ['Yas', 'TedaviSuresi', 'UygulamaSuresi']]
    
    print(f"Label encoded özellikler ({len(label_encoded_features)}): {label_encoded_features}")
    print(f"MultiLabel binary özellikler ({len(multilabel_features)}): İlk 5 - {multilabel_features[:5]}")
    print(f"Sayısal özellikler ({len(numeric_features)}): {numeric_features}")
    
    # Step 12: Save Results
    print("\n💾 STEP 12: SAVING RESULTS")
    print("-" * 30)
    
    # Ensure output directory exists
    os.makedirs("data", exist_ok=True)
    
    # Save final dataset
    output_path = "data/basit_pipeline.csv"
    df_final.to_csv(output_path, index=False)
    print(f"✅ ML-ready veri seti kaydedildi: {output_path}")
    
    # Save encoders
    with open('data/label_encoders_final.pkl', 'wb') as f:
        pickle.dump(label_encoders_final, f)
    print("✅ LabelEncoder'lar kaydedildi: data/label_encoders_final.pkl")
    
    with open('data/multilabel_encoders.pkl', 'wb') as f:
        pickle.dump(multilabel_encoders, f)
    print("✅ MultiLabelBinarizer'lar kaydedildi: data/multilabel_encoders.pkl")
    
    # Final summary
    print(f"\n=== FINAL ÖZET ===")
    print(f"📊 Veri boyutu: {df_final.shape[0]} satır x {df_final.shape[1]} sütun")
    print(f"🔢 Label encoded özellikler: {len(label_encoded_features)}")
    print(f"🏷️ MultiLabel binary özellikler: {len(multilabel_features)}")
    print(f"📈 Sayısal özellikler: {len(numeric_features)}")
    print(f"💾 Bellek kullanımı: {round(df_final.memory_usage(deep=True).sum() / 1024**2, 2)} MB")
    print(f"✅ Eksik değer: {df_final.isnull().sum().sum()}")
    
    print(f"\n🎯 Makine öğrenmesi için tamamen hazır!")
    print(f"   Bu veri seti virgüllü yapıları doğru şekilde encode eder")
    print(f"   ve tüm ML algoritmaları ile kullanılabilir.")
    
    return df_final

if __name__ == "__main__":
    run_simple_pipeline()
