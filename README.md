# Proyek Akhir Machine Learning: Klasifikasi Segmen Harga Properti

Aplikasi web ini menerapkan seluruh alur materi perkuliahan (Pertemuan 1–9):
- **Pertemuan 2–4:** CRISP-DM, Stratified Train-Test Split, Feature Engineering, dan `ColumnTransformer` + `Pipeline` anti-data leakage.
- **Pertemuan 5:** Decision Tree Classifier (CART & Pruning).
- **Pertemuan 6:** K-Nearest Neighbors (KNN) & Naive Bayes (GaussianNB).
- **Pertemuan 7:** Evaluasi Klasifikasi (Confusion Matrix, Accuracy, Precision, Recall, F1-Score, ROC-AUC, Stratified 5-Fold CV).
- **Pertemuan 9:** Support Vector Machine (SVM dengan RBF Kernel & GridSearchCV).

## Cara Menjalankan di VS Code / Terminal
1. Instal library:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Latih model dengan versi scikit-learn lokal Anda (penting agar tidak terjadi mismatch versi `.joblib`):
   ```bash
   python train_model.py
   ```
3. Jalankan aplikasi web Streamlit:
   ```bash
   python -m streamlit run app.py
   ```
