from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "resumes_preprocessed.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load preprocessed dataset (77 unique resumes)
df = pd.read_csv(DATA_PATH)
X = df["Clean_Text"].fillna("")
y = df["Category_Clean"]

# 2. Stratified train/test split (matching Phase 4)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Fit TF-IDF strictly on training data
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=3000,
    min_df=2,
    max_df=0.85,
    sublinear_tf=True,
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 4. Train and compare 5 models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42, class_weight="balanced"
    ),
    "Multinomial Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(random_state=42, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42, class_weight="balanced"
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
trained_models = {}

for name, model in models.items():
    cv_scores = cross_val_score(
        model, X_train_tfidf, y_train, cv=cv, scoring="f1_macro"
    )
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    trained_models[name] = model

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    results.append(
        {
            "Model": name,
            "Test_Accuracy": round(acc, 4),
            "Test_Precision_Macro": round(prec, 4),
            "Test_Recall_Macro": round(rec, 4),
            "Test_F1_Macro": round(f1, 4),
            "CV_F1_Mean": round(cv_scores.mean(), 4),
            "CV_F1_Std": round(cv_scores.std(), 4),
        }
    )

df_results = (
    pd.DataFrame(results)
    .sort_values(["Test_F1_Macro", "CV_F1_Mean"], ascending=False)
    .reset_index(drop=True)
)
print("\n=== Model Comparison ===")
print(df_results.to_string(index=False))

best_name = df_results.loc[0, "Model"]
best_model = trained_models[best_name]
y_pred_best = best_model.predict(X_test_tfidf)

print(f"\n=== Best Model: {best_name} ===")
print(classification_report(y_test, y_pred_best, zero_division=0))

# 5. Save confusion matrix
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred_best, labels=labels)
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels
)
plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.tight_layout()
cm_path = REPORTS_DIR / "confusion_matrix.png"
plt.savefig(cm_path, dpi=150)
plt.close()

# 6. Save artifacts for Streamlit
joblib.dump(tfidf, MODELS_DIR / "tfidf_vectorizer.joblib")
joblib.dump(best_model, MODELS_DIR / "resume_classifier.joblib")
df_results.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

print(
    f"\nSaved artifacts to:\n- {MODELS_DIR / 'tfidf_vectorizer.joblib'}\n"
    f"- {MODELS_DIR / 'resume_classifier.joblib'}\n"
    f"- {REPORTS_DIR / 'model_comparison.csv'}\n"
    f"- {cm_path}"
)
