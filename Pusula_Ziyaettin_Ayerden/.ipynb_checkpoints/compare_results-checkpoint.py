#!/usr/bin/env python3
"""
Script to compare pipeline results with notebook results
"""

import pandas as pd
import numpy as np
import os

def compare_results():
    """Compare pipeline results with notebook results"""
    
    print("🔍 COMPARING PIPELINE RESULTS WITH NOTEBOOK")
    print("=" * 50)
    
    # Check if both files exist
    pipeline_file = "data/ml_ready_data_multilabel.csv"
    notebook_file = "data/ml_ready_data_multilabel.csv"  # This should be the same file
    
    if not os.path.exists(pipeline_file):
        print(f"❌ Pipeline output file not found: {pipeline_file}")
        print("Please run the pipeline first.")
        return False
    
    # Load the data
    df_pipeline = pd.read_csv(pipeline_file)
    
    print(f"📊 Pipeline output shape: {df_pipeline.shape}")
    print(f"📊 Columns: {len(df_pipeline.columns)}")
    
    # Check data types
    print(f"\n📈 Data types:")
    print(df_pipeline.dtypes.value_counts())
    
    # Check for missing values
    missing_values = df_pipeline.isnull().sum()
    print(f"\n❓ Missing values: {missing_values.sum()}")
    
    if missing_values.sum() == 0:
        print("✅ No missing values found!")
    else:
        print("❌ Missing values found:")
        print(missing_values[missing_values > 0])
    
    # Analyze feature categories
    label_encoded_features = [col for col in df_pipeline.columns if col.endswith('_encoded')]
    multilabel_features = [col for col in df_pipeline.columns if any(x in col for x in ['KronikHastalik', 'Bolum', 'Tanilar', 'Alerji', 'UygulamaYerleri', 'TedaviAdi'])]
    numeric_features = [col for col in df_pipeline.columns if col in ['Yas', 'TedaviSuresi', 'UygulamaSuresi']]
    
    print(f"\n🏷️ Feature categories:")
    print(f"   Label encoded features: {len(label_encoded_features)}")
    print(f"   MultiLabel binary features: {len(multilabel_features)}")
    print(f"   Numeric features: {len(numeric_features)}")
    
    # Show first few rows
    print(f"\n📋 First 3 rows:")
    print(df_pipeline.head(3))
    
    # Show column names
    print(f"\n📝 Column names (first 10):")
    print(list(df_pipeline.columns[:10]))
    
    # Memory usage
    memory_usage = df_pipeline.memory_usage(deep=True).sum() / 1024**2
    print(f"\n💾 Memory usage: {round(memory_usage, 2)} MB")
    
    # Compare with expected notebook results
    expected_shape = (2235, 592)  # From notebook output
    expected_missing = 0
    expected_label_encoded = 3
    expected_numeric = 3
    
    print(f"\n🎯 COMPARISON WITH NOTEBOOK RESULTS:")
    print(f"   Shape: {df_pipeline.shape} (expected: {expected_shape})")
    print(f"   Missing values: {missing_values.sum()} (expected: {expected_missing})")
    print(f"   Label encoded features: {len(label_encoded_features)} (expected: {expected_label_encoded})")
    print(f"   Numeric features: {len(numeric_features)} (expected: {expected_numeric})")
    
    # Check if results match
    shape_match = df_pipeline.shape == expected_shape
    missing_match = missing_values.sum() == expected_missing
    label_match = len(label_encoded_features) == expected_label_encoded
    numeric_match = len(numeric_features) == expected_numeric
    
    if shape_match and missing_match and label_match and numeric_match:
        print("\n✅ ALL RESULTS MATCH THE NOTEBOOK!")
        return True
    else:
        print("\n❌ SOME RESULTS DON'T MATCH THE NOTEBOOK")
        if not shape_match:
            print(f"   Shape mismatch: got {df_pipeline.shape}, expected {expected_shape}")
        if not missing_match:
            print(f"   Missing values mismatch: got {missing_values.sum()}, expected {expected_missing}")
        if not label_match:
            print(f"   Label encoded features mismatch: got {len(label_encoded_features)}, expected {expected_label_encoded}")
        if not numeric_match:
            print(f"   Numeric features mismatch: got {len(numeric_features)}, expected {expected_numeric}")
        return False

if __name__ == "__main__":
    compare_results()
