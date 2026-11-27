================================================================
CUSTOMER SEGMENTATION DASHBOARD
================================================================

Project: Analisis Segmentasi Pelanggan & Prediksi Churn
Industry: Telecommunications (Telco)
Creator: Shafadel Lestariyan Liany
Date: November 2026

================================================================
DESKRIPSI PROJECT
================================================================

Dashboard ini merupakan aplikasi Streamlit untuk analisis 
segmentasi pelanggan menggunakan dataset Telco Customer Churn.
Dashboard menampilkan:

1. Overview & Ringkasan Eksekutif
   - Total pelanggan, jumlah segment, churn rate
   - Distribusi churn per kategori
   - Korelasi fitur numerik

2. Segmentasi Pelanggan (K-Means Clustering)
   - Visualisasi PCA 2D
   - Evaluasi jumlah cluster (Elbow & Silhouette)
   - Distribusi pelanggan per segment

3. Profil Segment
   - Karakteristik detail setiap segment
   - Rekomendasi strategi untuk setiap segment
   - Tabel profil lengkap

4. Prediksi Churn (Random Forest)
   - Model metrics (Accuracy, Precision, Recall, F1, AUC)
   - Distribusi risiko churn
   - Confusion matrix

5. Feature Importance
   - Top 15 fitur paling berpengaruh
   - Model performance gauge
   - Key insights

================================================================
COLOR PALETTE
================================================================

Dashboard menggunakan color palette autumn/warm tones:

• Camel Coat  : #C6B39A (Light beige - accent)
• Boho        : #7B694E (Warm brown - secondary)
• Rubine      : #8D3A3C (Deep red - highlight)
• Tamarind    : #3B1319 (Dark burgundy - primary text)
• Italian Roast: #2B0B0F (Deep brown - headers/sidebar)

Color palette ini dipilih untuk memberikan kesan:
✓ Profesional dan elegan
✓ Warm dan inviting
✓ Mudah dibaca (kontras baik)
✓ Cocok untuk presentasi bisnis

================================================================
CARA MENJALANKAN
================================================================

1. Install dependencies:
   pip install -r requirements.txt

2. Jalankan aplikasi:
   streamlit run app.py

3. Buka browser di:
   http://localhost:8501

================================================================
TEKNOLOGI YANG DIGUNAKAN
================================================================

• Python 3.13
• Streamlit 1.38.0
• Pandas 2.2.2
• NumPy 1.26.4
• Matplotlib 3.9.2
• Seaborn 0.13.2
• Scikit-learn 1.5.1
• Plotly 5.22.0

================================================================
METODE ANALISIS
================================================================

1. K-Means Clustering (K=4)
   - Feature engineering: 9 fitur
   - StandardScaler untuk normalisasi
   - PCA untuk visualisasi 2D

2. Random Forest Classifier
   - 300 estimators
   - Class weight: balanced
   - 5-fold Stratified Cross Validation
   - Out-of-fold predictions

3. Segment Naming Rules:
   - Berisiko Tinggi: Churn rate >= Q3
   - Loyal Premium: Tenure >= median AND Monthly >= median
   - Loyal Hemat: Tenure >= median
   - Baru Bernilai Tinggi: Monthly >= median
   - Baru Basic: Lainnya

================================================================
OUTPUT FILES
================================================================

• telco_segmented.csv    - Data dengan segment & churn proba
• segment_profile.csv    - Profil detail setiap segment
• feature_importance.csv - Importance score fitur
• model_metrics.csv      - Metrics model prediksi
• k_eval.csv            - Evaluasi jumlah cluster

================================================================
KONTAK
================================================================

Creator: Shafadel Lestariyan Liany
Project: Customer Segmentation Dashboard
Version: 1.0

================================================================