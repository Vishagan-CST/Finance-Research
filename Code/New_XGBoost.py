# New_XGBoost.py - Improved XGBoost Model with Better Generalization
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, log_loss, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

import xgboost as xgb
import joblib


# -----------------------------
# Paths
# -----------------------------
PROJECT_PATH = os.path.join(os.path.dirname(__file__), "..")
INPUT_FILE = os.path.join(PROJECT_PATH, "Data/Model_Training", "XGBoost_final_dataset.csv")
OUTPUT_DIR = os.path.join(PROJECT_PATH, "Data", "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv(INPUT_FILE)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"])

y = df["index_movement"].astype(int)
X = df.drop(columns=["date", "index_movement"])

print("✓ Loaded dataset:", df.shape)
print("✓ Features:", X.shape, " Target:", y.shape)
print("✓ Target distribution:\n", y.value_counts())
print(f"✓ Class balance: {y.value_counts()[1]}/{y.value_counts()[0]} = {y.value_counts()[1]/y.value_counts()[0]:.3f}")


# -----------------------------
# Feature Engineering: Add interaction features
# -----------------------------
print("\n✓ Creating interaction features...")
X['sentiment_x_market'] = X['sentiment_score'] * X['tf_market']
X['sentiment_x_fed'] = X['sentiment_score'] * X['tf_fed']
X['market_x_economy'] = X['tf_market'] * X['tf_economy']

print(f"✓ Enhanced features: {X.shape[1]} features")


# -----------------------------
# Feature Scaling (helps with convergence)
# -----------------------------
print("\n✓ Applying feature scaling...")
scaler = StandardScaler()
feature_names = X.columns.tolist()
X_scaled = scaler.fit_transform(X)
X = pd.DataFrame(X_scaled, columns=feature_names)


# -----------------------------
# Split (time-series safe)
# -----------------------------
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, shuffle=False
)

print(f"\n✓ Split sizes - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")


# -----------------------------
# Apply SMOTE to balance training data
# -----------------------------
print("\n✓ Applying SMOTE for class balancing...")
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"✓ Original training size: {X_train.shape[0]}")
print(f"✓ Balanced training size: {X_train_balanced.shape[0]}")
print(f"✓ Balanced class distribution:\n{pd.Series(y_train_balanced).value_counts()}")


# -----------------------------
# Improved Model with Better Hyperparameters
# -----------------------------
print("\n✓ Training improved XGBoost model...")

model = xgb.XGBClassifier(
    objective="binary:logistic",
    n_estimators=1500,          # Moderate number
    learning_rate=0.01,         # Slower learning for better generalization
    max_depth=3,                # Slightly deeper trees
    min_child_weight=5,         # Moderate regularization
    gamma=0.2,                  # Moderate split threshold
    subsample=0.7,              # Row sampling
    colsample_bytree=0.7,       # Column sampling
    colsample_bylevel=0.7,      # Per-level column sampling
    reg_alpha=0.1,              # L1 regularization
    reg_lambda=2.0,             # L2 regularization
    scale_pos_weight=1.0,       # Balanced by SMOTE
    random_state=42,
    eval_metric=["logloss", "error"],
    early_stopping_rounds=100
)

# Train with early stopping
model.fit(
    X_train_balanced, y_train_balanced,
    eval_set=[(X_train_balanced, y_train_balanced), (X_val, y_val)],
    verbose=50
)


# -----------------------------
# Cross-Validation on original training data
# -----------------------------
print("\n✓ Performing 5-fold cross-validation...")
cv_model = xgb.XGBClassifier(
    objective="binary:logistic",
    n_estimators=model.best_iteration if hasattr(model, 'best_iteration') else 1500,
    learning_rate=0.01,
    max_depth=3,
    min_child_weight=5,
    gamma=0.2,
    subsample=0.7,
    colsample_bytree=0.7,
    colsample_bylevel=0.7,
    reg_alpha=0.1,
    reg_lambda=2.0,
    random_state=42
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(cv_model, X_train_val, y_train_val, cv=skf, scoring='accuracy')

print(f"\n✓ Cross-Validation Scores: {cv_scores}")
print(f"✓ CV Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")


# -----------------------------
# Get training history
# -----------------------------
evals = model.evals_result()

train_logloss = evals["validation_0"]["logloss"]
val_logloss   = evals["validation_1"]["logloss"]

train_error = evals["validation_0"]["error"]
val_error   = evals["validation_1"]["error"]

train_acc = [1 - e for e in train_error]
val_acc   = [1 - e for e in val_error]

best_epoch = int(np.argmin(val_logloss)) + 1
print(f"\n✓ Best epoch: {best_epoch}")
print(f"✓ Best val logloss: {min(val_logloss):.4f}")
print(f"✓ Val accuracy at best epoch: {val_acc[best_epoch-1]:.4f}")


# -----------------------------
# Final predictions
# -----------------------------
train_proba = model.predict_proba(X_train)[:, 1]
val_proba   = model.predict_proba(X_val)[:, 1]
test_proba  = model.predict_proba(X_test)[:, 1]

train_pred = (train_proba >= 0.5).astype(int)
val_pred   = (val_proba >= 0.5).astype(int)
test_pred  = (test_proba >= 0.5).astype(int)


# -----------------------------
# Metrics
# -----------------------------
def print_metrics(name, y_true, pred, proba):
    acc = accuracy_score(y_true, pred)
    ll = log_loss(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    print(f"\n{name} Metrics:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Log Loss: {ll:.4f}")
    print(f"  ROC-AUC:  {auc:.4f}")
    print(classification_report(y_true, pred, digits=4))
    return acc, ll, auc

train_acc_final, train_ll_final, train_auc = print_metrics("TRAIN", y_train, train_pred, train_proba)
val_acc_final, val_ll_final, val_auc       = print_metrics("VAL", y_val, val_pred, val_proba)
test_acc_final, test_ll_final, test_auc    = print_metrics("TEST", y_test, test_pred, test_proba)


# -----------------------------
# Graphs: Loss + Accuracy
# -----------------------------
epochs = list(range(1, len(train_logloss) + 1))

plt.figure(figsize=(14, 5))

# Loss curve
plt.subplot(1, 2, 1)
plt.plot(epochs, train_logloss, label="Train loss", linewidth=2)
plt.plot(epochs, val_logloss, label="Val loss", linewidth=2)
plt.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.7, label=f'Best epoch ({best_epoch})')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Loss", fontsize=12)
plt.title("Training vs Validation Loss (Improved Model)", fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

# Accuracy curve
plt.subplot(1, 2, 2)
plt.plot(epochs, train_acc, label="Train accuracy", linewidth=2)
plt.plot(epochs, val_acc, label="Val accuracy", linewidth=2)
plt.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.7, label=f'Best epoch ({best_epoch})')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)
plt.title("Training vs Validation Accuracy (Improved Model)", fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "new_model_training_curves.png"), dpi=300, bbox_inches="tight")
plt.show()


# -----------------------------
# Confusion matrices (Val + Test)
# -----------------------------
def plot_cm(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["DOWN (0)", "UP (1)"],
        yticklabels=["DOWN (0)", "UP (1)"],
        cbar_kws={'label': 'Count'}
    )
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("Actual", fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches="tight")
    plt.show()

plot_cm(y_val, val_pred, "Validation Confusion Matrix (Improved)", "new_cm_val.png")
plot_cm(y_test, test_pred, "Test Confusion Matrix (Improved)", "new_cm_test.png")


# -----------------------------
# Feature Importance
# -----------------------------
print("\n✓ Generating feature importance plot...")
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 8))
top_features = feature_importance.head(15)
plt.barh(range(len(top_features)), top_features['importance'], color='steelblue')
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.title('Top 15 Feature Importances (Improved Model)', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "new_feature_importance.png"), dpi=300, bbox_inches="tight")
plt.show()


# -----------------------------
# Save model + summary
# -----------------------------
MODEL_FILE = os.path.join(OUTPUT_DIR, "new_xgboost_sp500_model.pkl")
SCALER_FILE = os.path.join(OUTPUT_DIR, "new_feature_scaler.pkl")

joblib.dump(model, MODEL_FILE)
joblib.dump(scaler, SCALER_FILE)

summary = pd.DataFrame([{
    "model_type": "Improved_XGBoost_with_SMOTE",
    "best_epoch": best_epoch,
    "cv_mean_accuracy": cv_scores.mean(),
    "cv_std_accuracy": cv_scores.std(),
    "train_accuracy": train_acc_final,
    "val_accuracy": val_acc_final,
    "test_accuracy": test_acc_final,
    "train_logloss": train_ll_final,
    "val_logloss": val_ll_final,
    "test_logloss": test_ll_final,
    "train_auc": train_auc,
    "val_auc": val_auc,
    "test_auc": test_auc,
    "features_count": len(feature_names),
    "smote_applied": True,
    "feature_scaling": True
}])

summary.to_csv(os.path.join(OUTPUT_DIR, "new_model_summary.csv"), index=False)

print(f"\n✓ Saved improved model: {MODEL_FILE}")
print(f"✓ Saved feature scaler: {SCALER_FILE}")
print(f"✓ Saved results in: {OUTPUT_DIR}")

print("\n" + "="*60)
print("IMPROVEMENT SUMMARY")
print("="*60)
print(f"Cross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
print(f"Test Accuracy: {test_acc_final:.4f}")
print(f"Test ROC-AUC: {test_auc:.4f}")
print("="*60)
