# Ziyaettin Ayerden
# e-mail: ziyayerden@gmail.com

# 🏥 Tıbbi Veri Ön İşleme Pipeline'ı

Bu proje, **Talent Academy Case Study** kapsamında geliştirilmiş kapsamlı bir tıbbi veri ön işleme pipeline'ıdır. Proje, Excel formatındaki ham tıbbi verileri makine öğrenmesi algoritmaları için hazır hale getiren modüler bir sistem içerir.

## 🎯 Proje Amacı

- **EDA (Exploratory Data Analysis)**: Veri setinin detaylı analizi ve keşfi
- **Veri Temizleme**: Eksik değerler, tutarsızlıklar ve format problemlerinin çözümü
- **Encoding**: Kategorik verilerin ML algoritmaları için uygun formata dönüştürülmesi
- **Modüler Yapı**: Yeniden kullanılabilir ve test edilebilir kod organizasyonu
- **Karşılaştırma**: Farklı yaklaşımların sonuçlarının doğrulanması

## 📁 Proje Yapısı

```
├── data/                                         # Veri dosyaları
│   ├── Talent_Academy_Case_DT_2025.xlsx         # Orijinal ham veri seti
│   ├── basit_pipeline.csv                       # Basit pipeline çıktısı
│   ├── modüler_pipeline.csv                     # Modüler pipeline çıktısı
│   ├── output_pipeline.csv                      # Ana pipeline notebook çıktısı
│   ├── output_pre.csv                           # Preprocessing notebook çıktısı
│   ├── label_encoders_final.pkl                 # LabelEncoder'lar (tüm pipeline'lar)
│   └── multilabel_encoders.pkl                  # MultiLabelBinarizer'lar (tüm pipeline'lar)
├── notebooks/                                    # Jupyter notebook'lar
│   ├── EDA.ipynb                                # Keşifsel veri analizi
│   └── Pre.ipynb                                # Ön işleme notebook'u
├── pipeline/                                     # Modüler pipeline kodu
│   ├── __init__.py                              # Package başlatma
│   ├── data_loader.py                           # Veri yükleme modülü
│   ├── preprocessor.py                          # Ön işleme modülü
│   ├── encoder.py                               # Encoding modülü
│   └── main.py                                  # Ana pipeline orkestratörü
├── comparison_results/                           # Karşılaştırma sonuçları
│   ├── comparison_summary_*.txt                 # Özet raporlar
│   ├── dataset_analysis_*.csv                   # Veri seti analizleri
│   └── pairwise_comparisons_*.csv               # İkili karşılaştırmalar
├── run_pipeline.py                              # Basit pipeline çalıştırıcı
├── test_pipeline.py                             # Pipeline test scripti
├── compare_results.py                           # Sonuç karşılaştırma aracı
├── Pipeline_Notebook.ipynb                      # Ana pipeline notebook'u
├── requirements.txt                             # Python bağımlılıkları
└── README.md                                    # Bu dokümantasyon
```

## 🚀 Kullanım

### 1. Gereksinimler

```bash
# Python bağımlılıklarını yükle
pip install -r requirements.txt
```

### 2. Pipeline Çalıştırma

#### 🏗️ Modüler Pipeline (Önerilen)
```bash
cd pipeline
python main.py
```
**Avantajları:**
- Modüler yapı
- Detaylı log çıktıları
- Hata ayıklama kolaylığı
- Yeniden kullanılabilir kod

**Çıktılar:**
- `data/modüler_pipeline.csv` - Final ML-ready veri seti
- `data/label_encoders_final.pkl` - LabelEncoder'lar
- `data/multilabel_encoders.pkl` - MultiLabelBinarizer'lar

#### ⚡ Basit Pipeline
```bash
python run_pipeline.py
```
**Avantajları:**
- Tek dosyada tüm işlemler
- Hızlı çalıştırma
- Basit anlaşılır kod

**Çıktılar:**
- `data/basit_pipeline.csv` - Final ML-ready veri seti
- `data/label_encoders_final.pkl` - LabelEncoder'lar
- `data/multilabel_encoders.pkl` - MultiLabelBinarizer'lar

#### 📓 Notebook Pipeline'ları

##### 🔍 EDA Notebook (Keşifsel Veri Analizi)
```bash
jupyter notebook notebooks/EDA.ipynb
```
**Amaç:** Veri setinin detaylı analizi ve keşfi
**Çıktılar:**
- Veri seti genel bilgileri ve istatistikleri
- Eksik değer analizi ve görselleştirmeleri
- Kategorik ve sayısal değişken analizleri
- Korelasyon matrisleri ve dağılım grafikleri
- Multilabel yapı analizleri
- İstatistiksel test sonuçları

##### 🧹 Preprocessing Notebook (Ön İşleme)
```bash
jupyter notebook notebooks/Pre.ipynb
```
**Amaç:** Veri ön işleme ve ML-ready format oluşturma
**Çıktılar:**
- `data/output_pre.csv` - Final ML-ready veri seti (2235 x 592)
- `data/label_encoders_final.pkl` - LabelEncoder'lar
- `data/multilabel_encoders.pkl` - MultiLabelBinarizer'lar
- Detaylı ön işleme adımları ve sonuçları
- Eksik değer imputasyon raporları
- Encoding stratejileri ve sonuçları

##### 🏥 Ana Pipeline Notebook
```bash
jupyter notebook Pipeline_Notebook.ipynb
```
**Amaç:** Tüm pipeline sürecinin notebook formatında çalıştırılması
**Çıktılar:**
- `data/output_pipeline.csv` - Final ML-ready veri seti
- Tüm pipeline adımlarının detaylı çıktıları
- Adım adım sonuç analizleri

### 3. Sonuçları Karşılaştırma
```bash
python compare_results.py
```
**Çıktılar:**
- Tüm pipeline sonuçlarının karşılaştırması (modüler, basit, notebook)
- Detaylı analiz raporları
- CSV formatında karşılaştırma sonuçları
- Veri seti boyutları ve özellik sayıları karşılaştırması
- Eksik değer durumu karşılaştırması
- Bellek kullanımı ve performans metrikleri

## 🔧 Pipeline Adımları

### 1. 📊 Veri Yükleme (`data_loader.py`)
- **Excel dosyasından veri yükleme**: `Talent_Academy_Case_DT_2025.xlsx`
- **İlk veri inceleme**: Boyut, sütun tipleri, eksik değer analizi
- **Kategorik değişken analizi**: Unique değer sayıları ve dağılımları
- **Veri kalitesi değerlendirmesi**: İlk gözlemler ve potansiyel problemler

### 2. 🧹 Ön İşleme (`preprocessor.py`)
- **Süre kolonlarını sayısal hale çevirme**: `TedaviSuresi`, `UygulamaSuresi`
- **Eksik değer temizleme**: Farklı formatlardaki eksik değerleri standardize etme
- **Kategorik imputasyon**: 
  - `Cinsiyet`, `KanGrubu` → En sık değer (SimpleImputer)
  - `Alerji`, `KronikHastalik` → 'yok' değeri (ConstantImputer)
  - `Bolum` → En sık değer
- **KNN imputasyonu**: 
  - `Tanilar` → KNN ile akıllı doldurma
  - `UygulamaYerleri` → KNN ile akıllı doldurma
- **Kategorik veri temizleme**: Büyük/küçük harf, boşluk standardizasyonu

### 3. 🏷️ Encoding (`encoder.py`)
- **Multilabel yapı analizi**: Virgüllü değerlerin tespiti ve analizi
- **MultiLabelBinarizer uygulama**: 
  - `KronikHastalik`, `Bolum`, `Tanilar`
  - `Alerji`, `UygulamaYerleri`, `TedaviAdi`
- **LabelEncoder uygulama**: 
  - `Cinsiyet`, `KanGrubu`, `Uyruk`
- **Final veri seti oluşturma**: ML-ready format

## 📊 Çıktılar

### 🎯 Final Veri Setleri
Tüm pipeline'lar aynı sonuçları üretir:

#### 📁 Dosya Konumları
- **Modüler Pipeline**: `data/modüler_pipeline.csv`
- **Basit Pipeline**: `data/basit_pipeline.csv`
- **Preprocessing Notebook**: `data/output_pre.csv`
- **Ana Pipeline Notebook**: `data/output_pipeline.csv`

#### 📊 Veri Seti Özellikleri
- **Boyut**: 2235 satır x 592 sütun
- **Özellik Kategorileri**:
  - **3 Label encoded özellik**: `Cinsiyet_encoded`, `KanGrubu_encoded`, `Uyruk_encoded`
  - **586 MultiLabel binary özellik**: Virgüllü yapıların binary dönüşümü
  - **3 Sayısal özellik**: `Yas`, `TedaviSuresi`, `UygulamaSuresi`

### 🔧 Encoder'lar
- **LabelEncoder'lar**: `data/label_encoders_final.pkl`
  - Cinsiyet, Kan Grubu, Uyruk için mapping bilgileri
- **MultiLabelBinarizer'lar**: `data/multilabel_encoders.pkl`
  - Virgüllü yapılar için binary encoding bilgileri

### 📓 Notebook Çıktıları

#### 🔍 EDA Notebook Çıktıları
- **Veri Seti Analizi**: Boyut, sütun tipleri, eksik değer sayıları
- **İstatistiksel Özetler**: Sayısal değişkenlerin temel istatistikleri
- **Eksik Değer Analizi**: Hangi kolonlarda ne kadar eksik değer var
- **Kategorik Değişken Analizi**: Unique değer sayıları ve dağılımları
- **Sayısal Değişken Analizi**: Korelasyon matrisleri, dağılım grafikleri
- **Multilabel Yapı Analizi**: Virgüllü değerlerin tespiti ve analizi
- **İstatistiksel Testler**: ANOVA testleri, korelasyon analizleri
- **Görselleştirmeler**: Histogramlar, boxplot'lar, heatmap'ler, pair plot'lar

#### 🧹 Preprocessing Notebook Çıktıları
- **Süre Dönüşümleri**: TedaviSuresi ve UygulamaSuresi'nin sayısal hale çevrilmesi
- **Eksik Değer İmputasyonu**: Her strateji için detaylı raporlar
- **Kategorik Veri Temizleme**: Normalizasyon ve standardizasyon sonuçları
- **Encoding Sonuçları**: LabelEncoder ve MultiLabelBinarizer uygulamaları
- **Final Veri Seti**: ML-ready format (2235 x 592)
- **Encoder Kaydetme**: Pickle formatında encoder'ların kaydedilmesi

#### 🏥 Ana Pipeline Notebook Çıktıları
- **Tüm Pipeline Adımları**: Her adımın detaylı çıktıları
- **Ara Sonuçlar**: Her işlem sonrası veri durumu
- **Final Veri Seti**: ML-ready format
- **Performans Metrikleri**: İşlem süreleri ve bellek kullanımı

### 📈 Veri Kalitesi
- **Eksik değer**: 0 (tamamen temizlenmiş)
- **Bellek kullanımı**: ~10 MB
- **İşlem süresi**: ~30 saniye
- **Tutarlılık**: Tüm pipeline'lar %100 uyumlu sonuçlar

## 🎯 Özellikler

### 🏗️ Modüler Yapı
- **Ayrı modüller**: Her işlem kendi sınıfında
- **Yeniden kullanılabilir kod**: Farklı projelerde kullanılabilir
- **Kolay test edilebilir**: Her modül bağımsız test edilebilir
- **Genişletilebilir**: Yeni özellikler kolayca eklenebilir

### 🧹 Eksik Değer İşleme
- **Kategorik değişkenler**: En sık değer stratejisi
- **Alerji/Kronik hastalık**: 'yok' değeri ile doldurma
- **KNN imputasyonu**: `Tanilar`, `UygulamaYerleri` için akıllı doldurma
- **Çoklu strateji**: Farklı kolonlar için farklı yaklaşımlar

### 🏷️ Encoding Stratejisi
- **Virgüllü yapılar**: MultiLabelBinarizer ile binary dönüşüm
- **Tek değerli kategoriler**: LabelEncoder ile sayısal dönüşüm
- **Sayısal değişkenler**: Orijinal değerler korunur
- **Akıllı tespit**: Virgül içeren değerler otomatik tespit edilir

### 🧽 Veri Temizleme
- **Büyük/küçük harf tutarlılığı**: Title case standardizasyonu
- **Boşluk temizleme**: Fazla boşlukların kaldırılması
- **Özel durumlar**: 'Nan', 'None' gibi değerlerin 'Yok' ile değiştirilmesi
- **Tutarlılık kontrolü**: Benzer değerlerin birleştirilmesi

## 📈 Performans

- **Bellek Kullanımı**: ~10 MB
- **Eksik Değer**: 0 (tamamen temizlenmiş)
- **İşlem Süresi**: ~30 saniye
- **Tutarlılık**: Tüm pipeline'lar %100 uyumlu sonuçlar
- **Ölçeklenebilirlik**: Büyük veri setleri için optimize edilmiş

## 🔍 Doğrulama ve Test

### ✅ Sonuç Doğrulama
Pipeline çıktıları notebook sonuçları ile karşılaştırılabilir:

```python
# Beklenen sonuçlar (notebook'tan)
expected_shape = (2235, 592)
expected_missing = 0
expected_label_encoded = 3
expected_numeric = 3

# Pipeline sonuçları
actual_shape = df.shape
actual_missing = df.isnull().sum().sum()
# ... diğer karşılaştırmalar
```

### 🧪 Test Stratejisi
- **Unit Testler**: Her modül için ayrı testler
- **Integration Testler**: Pipeline'ın bütünsel testi
- **Karşılaştırma Testleri**: Farklı yaklaşımların doğrulanması
- **Performans Testleri**: Bellek ve süre optimizasyonu

## 🛠️ Geliştirme

### 🆕 Yeni Özellik Ekleme
1. **Modül geliştirme**: İlgili modülde yeni fonksiyon ekle
2. **Pipeline entegrasyonu**: `main.py`'de pipeline'a entegre et
3. **Test ve dokümantasyon**: Test et ve dokümante et
4. **Karşılaştırma**: Sonuçları mevcut pipeline'larla karşılaştır

### 🐛 Hata Ayıklama
- **Modüler test**: Her modül bağımsız test edilebilir
- **Detaylı loglar**: Her adımda detaylı çıktılar
- **Adım adım kontrol**: Her işlem sonrası sonuç kontrolü
- **Karşılaştırma araçları**: `compare_results.py` ile doğrulama

## 📝 Önemli Notlar

- **Tutarlılık**: Pipeline, notebook'taki tüm işlemleri aynı sırada gerçekleştirir
- **Doğruluk**: Sonuçlar notebook ile %100 uyumludur
- **Genişletilebilirlik**: Modüler yapı sayesinde kolay genişletilebilir
- **Production Ready**: Production ortamında kullanıma hazır
- **Performans**: Optimize edilmiş bellek ve süre kullanımı

## 🎓 Öğrenme Kaynakları

### 📚 Kullanılan Teknolojiler
- **pandas**: Veri manipülasyonu ve analizi
- **scikit-learn**: Makine öğrenmesi araçları
- **numpy**: Sayısal hesaplamalar
- **pickle**: Model ve encoder kaydetme

### 🔍 Veri Bilimi Kavramları
- **EDA (Exploratory Data Analysis)**: Keşifsel veri analizi
- **Missing Value Imputation**: Eksik değer doldurma stratejileri
- **Feature Engineering**: Özellik mühendisliği
- **Encoding**: Kategorik veri dönüşümleri