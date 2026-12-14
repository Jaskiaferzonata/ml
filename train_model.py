import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from preprocessing_eda import load_and_prepare_data, build_preprocessor

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    _, _, X, y, threshold_price = load_and_prepare_data(os.path.join(base_dir, "data.csv"))

    # Stratified Train-Test Split 80:20 di awal (Pertemuan 2 & 7)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    preprocessor = build_preprocessor()

    # Algoritma sesuai materi kuliah (Pertemuan 5, 6, dan 9)
    models_and_grids = {
        "Decision Tree (CART)": (
            DecisionTreeClassifier(random_state=42),
            {"model__max_depth": [5, 8, 12], "model__min_samples_leaf": [5, 10]}
        ),
        "KNN Classifier": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [5, 9, 13], "model__weights": ["uniform", "distance"]}
        ),
        "Naive Bayes (Gaussian)": (
            GaussianNB(),
            {"model__var_smoothing": [1e-9, 1e-7, 1e-5]}
        ),
        "SVM (RBF Kernel)": (
            SVC(kernel="rbf", probability=True, random_state=42),
            {"model__C": [1.0, 5.0], "model__gamma": ["scale", 0.01]}
        )
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    best_estimators = {}

    for name, (clf, param_grid) in models_and_grids.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        grid = GridSearchCV(pipe, param_grid, cv=skf, scoring="f1", n_jobs=-1)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        best_estimators[name] = best_model

        cv_res = cross_validate(
            best_model, X_train, y_train, cv=skf,
            scoring=("accuracy", "precision", "recall", "f1", "roc_auc"),
            n_jobs=-1
        )
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Best_Params": str(grid.best_params_).replace("model__", ""),
            "CV_F1_Mean": round(cv_res["test_f1"].mean(), 4),
            "CV_F1_SD": round(cv_res["test_f1"].std(), 4),
            "Test_Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Test_Precision": round(precision_score(y_test, y_pred), 4),
            "Test_Recall": round(recall_score(y_test, y_pred), 4),
            "Test_F1": round(f1_score(y_test, y_pred), 4),
            "Test_ROC_AUC": round(roc_auc_score(y_test, y_prob), 4)
        })

    res_df = pd.DataFrame(results)
    print("=== HASIL KOMPARASI MODEL KLASIFIKASI (MATERI PERTEMUAN 5, 6, 9) ===")
    print(res_df.to_string(index=False))

    best_row = res_df.sort_values(by="CV_F1_Mean", ascending=False).iloc[0]
    best_name = best_row["Model"]

    bundle = {
        "best_model_name": best_name,
        "best_model": best_estimators[best_name],
        "all_models": best_estimators,
        "metrics_df": res_df,
        "threshold_price": threshold_price
    }
    out_path = os.path.join(base_dir, "model_klasifikasi_properti.joblib")
    joblib.dump(bundle, out_path)
    print(f"\nModel terbaik ({best_name}) dan seluruh model komparasi disimpan ke: {out_path}")

if __name__ == "__main__":
    main()
