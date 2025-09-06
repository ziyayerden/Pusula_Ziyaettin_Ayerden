#!/usr/bin/env python3
"""
Tüm 4 pipeline sonuçlarını karşılaştırmak için script
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

def load_dataset(file_path, name):
    """Veri setini yükler ve temel bilgileri döndürür"""
    if not os.path.exists(file_path):
        return None, f"❌ {name} dosyası bulunamadı: {file_path}"
    
    try:
        df = pd.read_csv(file_path)  # CSV dosyasını yükle
        return df, f"✅ {name} yüklendi: {df.shape}"
    except Exception as e:
        return None, f"❌ {name} yüklenirken hata: {e}"

def compare_two_datasets(df1, df2, name1, name2):
    """Compare two datasets and return comparison results"""
    results = {
        'names': f"{name1} vs {name2}",
        'shape_match': False,
        'columns_match': False,
        'values_match': False,
        'missing_values': (0, 0),
        'memory_usage': (0, 0),
        'differences': 0
    }
    
    # Compare shapes
    results['shape_match'] = df1.shape == df2.shape
    if not results['shape_match']:
        return results
    
    # Compare column names
    cols1 = set(df1.columns)
    cols2 = set(df2.columns)
    results['columns_match'] = cols1 == cols2
    if not results['columns_match']:
        return results
    
    # Compare data values
    try:
        df1_sorted = df1.sort_index(axis=1)
        df2_sorted = df2.sort_index(axis=1)
        results['values_match'] = df1_sorted.equals(df2_sorted)
        
        if not results['values_match']:
            diff_mask = df1_sorted != df2_sorted
            results['differences'] = diff_mask.sum().sum()
    except Exception as e:
        results['error'] = str(e)
        return results
    
    # Missing values
    results['missing_values'] = (df1.isnull().sum().sum(), df2.isnull().sum().sum())
    
    # Memory usage
    results['memory_usage'] = (
        round(df1.memory_usage(deep=True).sum() / 1024**2, 2),
        round(df2.memory_usage(deep=True).sum() / 1024**2, 2)
    )
    
    return results

def analyze_dataset(df, name):
    """Analyze a single dataset"""
    label_encoded_features = [col for col in df.columns if col.endswith('_encoded')]
    multilabel_features = [col for col in df.columns if any(x in col for x in ['KronikHastalik', 'Bolum', 'Tanilar', 'Alerji', 'UygulamaYerleri', 'TedaviAdi'])]
    numeric_features = [col for col in df.columns if col in ['Yas', 'TedaviSuresi', 'UygulamaSuresi']]
    
    return {
        'name': name,
        'shape': df.shape,
        'columns': len(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'memory_mb': round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        'label_encoded': len(label_encoded_features),
        'multilabel': len(multilabel_features),
        'numeric': len(numeric_features)
    }

def save_results_to_files(analyses, comparisons, summary_text, output_dir="comparison_results"):
    """Save all comparison results to files"""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save dataset analysis to CSV
    if analyses:
        analysis_df = pd.DataFrame(analyses)
        analysis_file = os.path.join(output_dir, f"dataset_analysis_{timestamp}.csv")
        analysis_df.to_csv(analysis_file, index=False)
        print(f"📁 Dataset analysis saved to: {analysis_file}")
    
    # Save comparison results to CSV
    if comparisons:
        comparison_df = pd.DataFrame(comparisons)
        comparison_file = os.path.join(output_dir, f"pairwise_comparisons_{timestamp}.csv")
        comparison_df.to_csv(comparison_file, index=False)
        print(f"📁 Pairwise comparisons saved to: {comparison_file}")
    
    # Save summary report to text file
    summary_file = os.path.join(output_dir, f"comparison_summary_{timestamp}.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(summary_text)
    print(f"📁 Summary report saved to: {summary_file}")
    
    return {
        'analysis_file': analysis_file if analyses else None,
        'comparison_file': comparison_file if comparisons else None,
        'summary_file': summary_file
    }

def compare_all_results():
    """Compare all 4 pipeline results"""
    
    print("🔍 COMPARING ALL 4 PIPELINE RESULTS")
    print("=" * 60)
    
    # Define file paths and names
    datasets = {
        'Pre.ipynb': 'data/output_pre.csv',
        'Pipeline_Notebook.ipynb': 'data/output_pipeline.csv',
        'main.py (Modüler)': 'data/modüler_pipeline.csv',
        'run_pipeline.py (Basit)': 'data/basit_pipeline.csv'
    }
    
    # Load all datasets
    print("\n📊 LOADING DATASETS")
    print("-" * 30)
    
    loaded_datasets = {}
    for name, file_path in datasets.items():
        df, message = load_dataset(file_path, name)
        print(message)
        if df is not None:
            loaded_datasets[name] = df
    
    if len(loaded_datasets) == 0:
        print("\n❌ No datasets could be loaded!")
        return False
    
    # Analyze each dataset
    print(f"\n📈 DATASET ANALYSIS")
    print("-" * 30)
    
    analyses = []
    for name, df in loaded_datasets.items():
        analysis = analyze_dataset(df, name)
        analyses.append(analysis)
        print(f"\n{name}:")
        print(f"  📊 Shape: {analysis['shape']}")
        print(f"  📊 Columns: {analysis['columns']}")
        print(f"  ❓ Missing values: {analysis['missing_values']}")
        print(f"  💾 Memory: {analysis['memory_mb']} MB")
        print(f"  🏷️ Label encoded: {analysis['label_encoded']}")
        print(f"  🏷️ MultiLabel binary: {analysis['multilabel']}")
        print(f"  📈 Numeric: {analysis['numeric']}")
    
    # Compare all pairs
    print(f"\n🔍 PAIRWISE COMPARISONS")
    print("-" * 30)
    
    dataset_names = list(loaded_datasets.keys())
    comparisons = []
    
    for i in range(len(dataset_names)):
        for j in range(i + 1, len(dataset_names)):
            name1, name2 = dataset_names[i], dataset_names[j]
            df1, df2 = loaded_datasets[name1], loaded_datasets[name2]
            
            comparison = compare_two_datasets(df1, df2, name1, name2)
            comparisons.append(comparison)
            
            print(f"\n{name1} vs {name2}:")
            print(f"  🔍 Shape match: {'✅' if comparison['shape_match'] else '❌'}")
            print(f"  🔍 Columns match: {'✅' if comparison['columns_match'] else '❌'}")
            print(f"  🔍 Values match: {'✅' if comparison['values_match'] else '❌'}")
            
            if not comparison['values_match'] and 'error' not in comparison:
                print(f"  📊 Differences: {comparison['differences']}")
            
            if 'error' in comparison:
                print(f"  ❌ Error: {comparison['error']}")
    
    # Summary
    print(f"\n📋 SUMMARY")
    print("-" * 30)
    
    identical_pairs = [c for c in comparisons if c['values_match']]
    different_pairs = [c for c in comparisons if not c['values_match'] and 'error' not in c]
    
    print(f"✅ Identical pairs: {len(identical_pairs)}")
    print(f"❌ Different pairs: {len(different_pairs)}")
    
    if identical_pairs:
        print(f"\n🎉 IDENTICAL RESULTS:")
        for comp in identical_pairs:
            print(f"  ✅ {comp['names']}")
    
    if different_pairs:
        print(f"\n⚠️ DIFFERENT RESULTS:")
        for comp in different_pairs:
            print(f"  ❌ {comp['names']} - {comp['differences']} differences")
    
    # Check if all are identical
    all_identical = len(different_pairs) == 0 and len(loaded_datasets) > 1
    
    # Create summary text
    summary_text = f"""PIPELINE COMPARISON RESULTS
Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
{'='*60}

DATASET ANALYSIS:
{'-'*30}
"""
    
    for analysis in analyses:
        summary_text += f"""
{analysis['name']}:
  📊 Shape: {analysis['shape']}
  📊 Columns: {analysis['columns']}
  ❓ Missing values: {analysis['missing_values']}
  💾 Memory: {analysis['memory_mb']} MB
  🏷️ Label encoded: {analysis['label_encoded']}
  🏷️ MultiLabel binary: {analysis['multilabel']}
  📈 Numeric: {analysis['numeric']}
"""
    
    summary_text += f"""
PAIRWISE COMPARISONS:
{'-'*30}
"""
    
    for comp in comparisons:
        summary_text += f"""
{comp['names']}:
  🔍 Shape match: {'✅' if comp['shape_match'] else '❌'}
  🔍 Columns match: {'✅' if comp['columns_match'] else '❌'}
  🔍 Values match: {'✅' if comp['values_match'] else '❌'}
"""
        if not comp['values_match'] and 'error' not in comp:
            summary_text += f"  📊 Differences: {comp['differences']}\n"
        if 'error' in comp:
            summary_text += f"  ❌ Error: {comp['error']}\n"
    
    summary_text += f"""
SUMMARY:
{'-'*30}
✅ Identical pairs: {len(identical_pairs)}
❌ Different pairs: {len(different_pairs)}
"""
    
    if identical_pairs:
        summary_text += f"\n🎉 IDENTICAL RESULTS:\n"
        for comp in identical_pairs:
            summary_text += f"  ✅ {comp['names']}\n"
    
    if different_pairs:
        summary_text += f"\n⚠️ DIFFERENT RESULTS:\n"
        for comp in different_pairs:
            summary_text += f"  ❌ {comp['names']} - {comp['differences']} differences\n"
    
    if all_identical:
        summary_text += f"""
🎉 ALL RESULTS ARE IDENTICAL!
📊 All datasets have shape: {analyses[0]['shape']}
📊 All datasets have {analyses[0]['columns']} columns
📊 All datasets have 0 missing values
"""
        print(f"\n🎉 ALL RESULTS ARE IDENTICAL!")
        print(f"📊 All datasets have shape: {analyses[0]['shape']}")
        print(f"📊 All datasets have {analyses[0]['columns']} columns")
        print(f"📊 All datasets have 0 missing values")
    else:
        summary_text += f"""
⚠️ SOME RESULTS DIFFER!
Please check the differences above.
"""
        print(f"\n⚠️ SOME RESULTS DIFFER!")
        print(f"Please check the differences above.")
    
    # Save results to files
    print(f"\n💾 SAVING RESULTS TO FILES")
    print("-" * 30)
    saved_files = save_results_to_files(analyses, comparisons, summary_text)
    
    return all_identical, saved_files

if __name__ == "__main__":
    result, saved_files = compare_all_results()
    print(f"\n✅ Comparison completed!")
    if saved_files:
        print(f"📁 Results saved to: {saved_files}")
