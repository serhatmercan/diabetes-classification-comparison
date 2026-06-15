import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv("Diabetes.csv")

print("Original shape:", df.shape)
print("\nColumn names:\n", df.columns.tolist())
print("\nFirst 5 rows:\n", df.head())

# ── 2. Drop appropriate columns ───────────────────────────────────────────────
# SkinThickness and Insulin have many zero (missing) values, so they add noise rather than useful information.
cols_to_drop = ["SkinThickness", "Insulin"]
df_dropped = df.drop(columns=cols_to_drop)

print("\n--- After dropping:", cols_to_drop, "---")
print("New shape:", df_dropped.shape)

# ── 3. Features and target ────────────────────────────────────────────────────
X = df_dropped.drop(columns=["Outcome"])
y = df_dropped["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── 4. Comparison function ────────────────────────────────────────────────────
def compare_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n" + "=" * 50)
    print(f"  Model: {name}")
    print("=" * 50)
    print(f"Accuracy Score : {accuracy_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

# ── 5. Run all models ─────────────────────────────────────────────────────────
models = {
    "SVM": SVC(kernel="rbf", random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Naive Bayes": GaussianNB(),
}

for name, model in models.items():
    compare_model(name, model, X_train, X_test, y_train, y_test)
