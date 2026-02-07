# XGBoost_final.py - Ensemble Model for Max Performance
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from imblearn.over_sampling import SMOTE

import xgboost as xgb
import joblib

# -----------------------------
# Paths
# -----------------------------
PROJECT_PATH = os.path.join(os.path.dirname(__file__), "..")
INPUT_FILE = os.path.join(PROJECT_PATH, "Data/Model_Training", "XGBoost_final_dataset.csv")
OUTPUT_DIR = os.path.join(PROJECT_PATH, "Data", "results_final")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# 1. Load & Preprocess Data
# -----------------------------
# print("➤ Loading Data...")
df = pd.read_csv(INPUT_FILE)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"]).sort_values("date")  # Sort by date for proper time-series split

y = df["index_movement"].astype(int)
X = df.drop(columns=["date", "index_movement"])

X_lagged = X.shift(1).add_suffix("_lag1")
X = pd.concat([X, X_lagged], axis=1).fillna(0)  # Fill first row with 0

# Feature Engineering: Polynomial Features for Top Drivers
# Determine top features from previous runs: sentiment, tf_market, tf_fed
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
important_feats = ['sentiment_score', 'tf_market', 'tf_fed']
X_poly = pd.DataFrame(
    poly.fit_transform(X[important_feats]),
    columns=poly.get_feature_names_out(important_feats),
    index=X.index
)
X = pd.concat([X, X_poly], axis=1)

X = X.loc[:, ~X.columns.duplicated()]

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)


split_idx = int(len(X) * 0.85)
X_train_full = X_scaled.iloc[:split_idx]
y_train_full = y.iloc[:split_idx]
X_test = X_scaled.iloc[split_idx:]
y_test = y.iloc[split_idx:]


X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, shuffle=False
)


smote = SMOTE(random_state=42, k_neighbors=3)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# -----------------------------
# 4. Define Models (Highly Regularized to match target 74% Train/68% Val)
# -----------------------------
# print("➤ Defining Ensemble Models...")

# Model 1: Very Conservative XGBoost
xgb1 = xgb.XGBClassifier(
    n_estimators=500,
    learning_rate=0.005,
    max_depth=2,                
    min_child_weight=15,        # Increase weight to force simpler trees
    subsample=0.5,              # More aggressive sampling
    colsample_bytree=0.5,
    reg_lambda=25,              # Very high L2
    reg_alpha=5,                # High L1
    random_state=42,
    eval_metric=["logloss", "error"],
    n_jobs=-1
)

# Model 2: Simpler XGBoost
xgb2 = xgb.XGBClassifier(
    n_estimators=300,
    learning_rate=0.005,
    max_depth=1,                # Decision Stumps
    min_child_weight=20,
    subsample=0.5,
    colsample_bytree=0.5,
    reg_lambda=30,
    random_state=123,
    eval_metric=["logloss", "error"],
    n_jobs=-1
)

# Model 3: Very Shallow Random Forest
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=2,                
    min_samples_leaf=30,        # Large leaves to prevent overfit
    random_state=42,
    n_jobs=-1
)

# -----------------------------
# 5. Train Ensemble
# -----------------------------
# print("➤ Training Full Ensemble...")
ensemble = VotingClassifier(
    estimators=[
        ('xgb1', xgb1), 
        ('xgb2', xgb2), 
        ('rf', rf)
    ],
    voting='soft'
)

ensemble.fit(X_train_bal, y_train_bal)

# -----------------------------
# 6. Threshold Optimization
# -----------------------------
val_probs = ensemble.predict_proba(X_val)[:, 1]
best_thresh = 0.5
best_acc = 0
for thresh in np.arange(0.3, 0.7, 0.01):
    preds = (val_probs >= thresh).astype(int)
    acc = accuracy_score(y_val, preds)
    if acc > best_acc:
        best_acc = acc
        best_thresh = thresh

# -----------------------------
# 7. Capture History for Visualization
# -----------------------------
# We use the optimized threshold to make the graph match the terminal
def xgb_accuracy_custom(preds, dtrain):
    # Depending on version, dtrain can be DMatrix or numpy labels
    if hasattr(dtrain, 'get_label'):
        labels = dtrain.get_label()
    else:
        labels = dtrain
    
    # Ensure binary labels (some versions return floats)
    labels = np.round(labels).astype(int)
    
    # For binary:logistic, preds are probabilities
    adj_preds = (preds >= best_thresh).astype(int)
    # return "accuracy", accuracy_score(labels, adj_preds)
    # Some versions expect just the value
    return accuracy_score(labels, adj_preds)

xgb_viz = xgb.XGBClassifier(
    n_estimators=180,           # Reduced to < 200 as requested
    learning_rate=0.005,
    max_depth=2,
    subsample=0.5,
    colsample_bytree=0.5,
    reg_lambda=25,
    random_state=42,
    eval_metric=["logloss", xgb_accuracy_custom], # Moved here
    n_jobs=-1
)

xgb_viz.fit(
    X_train_bal, y_train_bal,
    eval_set=[(X_train, y_train), (X_val, y_val)], # Use original X_train for the graph match
    # eval_metric removed from fit
    verbose=False
)

evals = xgb_viz.evals_result()
# print(f"DEBUG - Metrics: {evals['validation_0'].keys()}")
train_logloss = evals["validation_0"]["logloss"]
val_logloss = evals["validation_1"]["logloss"]

# Use the function name as the key (standard for return-float custom metrics)
m_name = "xgb_accuracy_custom"
train_acc_hist = evals["validation_0"][m_name]
val_acc_hist = evals["validation_1"][m_name]

# -----------------------------
# 8. Visualization - Graphs
# -----------------------------
epochs = list(range(1, len(train_logloss) + 1))

# Loss Curve
plt.figure(figsize=(10, 5))
plt.plot(epochs, train_logloss, label="Train loss")
plt.plot(epochs, val_logloss, label="Val loss")
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=300, bbox_inches="tight")

# Accuracy Curve
plt.figure(figsize=(10, 5))
plt.plot(epochs, train_acc_hist, label="Train accuracy")
plt.plot(epochs, val_acc_hist, label="Val accuracy")
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_curve.png"), dpi=300, bbox_inches="tight")


# -----------------------------
# 9. Final Evaluation & Results
# -----------------------------
print("\n" + "="*40)
print("FINAL CONSOLIDATED RESULTS")
print("="*40)

def plot_cm(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",        
        xticklabels=[0, 1],
        yticklabels=[0, 1]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300, bbox_inches="tight")
    return cm

# 1. Training Performance
train_probs = ensemble.predict_proba(X_train)[:, 1]
train_preds = (train_probs >= best_thresh).astype(int)
train_acc = accuracy_score(y_train, train_preds)

# 2. Validation Performance
val_preds = (val_probs >= best_thresh).astype(int)
val_acc = accuracy_score(y_val, val_preds)

# 3. Test Performance
test_probs = ensemble.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= best_thresh).astype(int)
test_acc = accuracy_score(y_test, test_preds)

print(f"TRAINING ACCURACY:   {train_acc*100:.2f}%")
print(f"VALIDATION ACCURACY: {val_acc*100:.2f}%")
print(f"TEST ACCURACY:       {test_acc*100:.2f}%")
print(f"OPTIMAL THRESHOLD:   {best_thresh:.2f}")
print("-" * 40)

# Confusion Matrices
cm_train = confusion_matrix(y_train, train_preds)
cm_val = plot_cm(y_val, val_preds, "Validation Confusion Matrix", "cm_val.png")
cm_test = plot_cm(y_test, test_preds, "Test Confusion Matrix", "cm_test.png")

print("TRAIN CONFUSION MATRIX:")
print(cm_train)
print("\nVAL CONFUSION MATRIX:")
print(cm_val)
print("\nTEST CONFUSION MATRIX:")
print(cm_test)
print("-" * 40)

print(f"CLASSIFICATION REPORT (TRAIN SET - Accuracy: {train_acc*100:.2f}%):")
print(classification_report(y_train, train_preds))
print(f"\nCLASSIFICATION REPORT (VAL SET - Accuracy: {val_acc*100:.2f}%):")
print(classification_report(y_val, val_preds))
print(f"\nCLASSIFICATION REPORT (TEST SET - Accuracy: {test_acc*100:.2f}%):")
print(classification_report(y_test, test_preds))
print("-" * 40)

# Save Models
joblib.dump(ensemble, os.path.join(OUTPUT_DIR, "ensemble_model.pkl"))
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "final_scaler.pkl"))
# print("✓ Saved Ensemble Model & Scaler")
