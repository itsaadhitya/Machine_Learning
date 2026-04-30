"""
FILE: 03_train_model.py
PROJECT: Student Dropout Prediction — In-Database ML System
PURPOSE: Loads data from MySQL, trains two classifiers, evaluates
         them with multiple metrics, and writes predictions and
         metrics back to the database.

ML PIPELINE OVERVIEW:
    1. Load — multi-table SQL JOIN → flat DataFrame
    2. Preprocess — encode categories, scale features, split data
    3. Train — Logistic Regression (baseline) + Random Forest
    4. Evaluate — accuracy, precision, recall, F1, ROC-AUC
    5. Persist — predictions + metrics written back to MySQL

WHY TWO MODELS?
    Logistic Regression: simple, interpretable baseline. Good for
    understanding which features have the strongest linear effect.
    Random Forest: ensemble of decision trees that captures
    non-linear interactions between features; typically more accurate.

DEPENDENCIES:
    pip install scikit-learn pandas numpy matplotlib seaborn mysql-connector-python
"""

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from mysql.connector import Error
import mysql.connector
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib
# Non-interactive backend — saves plots to file, no GUI needed
matplotlib.use('Agg')


# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------
DB_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "11111",  # ← change this
    "database": "student_analytics"
}


# ---------------------------------------------------------------
# STEP 1 — LOAD DATA FROM MYSQL
# A single JOIN query retrieves all features and the target label
# from four separate tables into one flat DataFrame.
# This avoids loading tables individually and merging in Python,
# which would be slower and use more memory.
# ---------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """
    Executes a four-table INNER JOIN to produce a flat dataset.
    INNER JOIN returns only rows that have a match in all tables —
    any student missing a performance, engagement, or outcome record
    is automatically excluded (data integrity guarantee).
    """
    query = """
        SELECT
            s.student_id,
            s.age,
            s.department,
            ap.attendance_rate,
            ap.assignment_score,
            ap.midterm_score,
            ap.final_score,
            ap.submission_delay,
            e.lms_logins,
            e.forum_posts,
            e.resources_accessed,
            e.video_watch_pct,
            o.dropout                -- Target label (0 = stayed, 1 = dropped out)
        FROM students s
            INNER JOIN academic_performance ap ON s.student_id = ap.student_id
            INNER JOIN engagement           e  ON s.student_id = e.student_id
            INNER JOIN outcome              o  ON s.student_id = o.student_id
        ORDER BY s.student_id
    """
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        # pd.read_sql() streams results directly into a DataFrame
        df = pd.read_sql(query, conn)
        print(
            f"✅ Loaded {len(df)} records | Dropout rate: {df['dropout'].mean():.1%}")
        return df
    except Error as e:
        print(f"❌ {e}")
        return pd.DataFrame()
    finally:
        if conn.is_connected():
            conn.close()


# ---------------------------------------------------------------
# STEP 2 — PREPROCESS
# Converts raw data into the numerical format ML models require.
# ---------------------------------------------------------------
def preprocess(df: pd.DataFrame):
    """
    Three preprocessing steps:

    1. One-Hot Encoding (pd.get_dummies):
       ML models require numerical inputs. 'department' is a
       categorical string, so we create one binary column per
       unique department. drop_first=True drops one column to
       avoid multicollinearity (the "dummy variable trap").
       Example:
         department = "Business" → business=1, engineering=0, ...

    2. Train/Test Split (80/20):
       stratify=y ensures the dropout proportion is the same in
       both splits. Without stratification, a random split could
       put most dropout cases in one set, distorting evaluation.

    3. StandardScaler:
       Transforms features to mean=0, std=1.
       Essential for Logistic Regression: without scaling, a feature
       in range [0, 10000] dominates one in range [0, 1] purely due
       to magnitude, not predictive power.
       fit_transform() on TRAIN data only — the test set is scaled
       using the training mean/std to prevent data leakage.

    Returns:
        X_train_sc, X_test_sc  — scaled feature matrices
        y_train, y_test        — target label vectors
        scaler                 — fitted scaler (reused for full-dataset predictions)
        feature_names          — column names (used for feature importance plot)
    """
    df_enc = pd.get_dummies(df, columns=["department"], drop_first=True)

    X = df_enc.drop(columns=["student_id", "dropout"])  # Features only
    y = df_enc["dropout"]                                 # Target label

    feature_names = X.columns.tolist()

    # stratify=y preserves class balance in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    # Learn scale from training data
    X_train_sc = scaler.fit_transform(X_train)
    # Apply same scale to test data
    X_test_sc = scaler.transform(X_test)

    print(
        f"   Train: {len(X_train)} | Test: {len(X_test)} | Features: {len(feature_names)}")
    return X_train_sc, X_test_sc, y_train, y_test, scaler, feature_names


# ---------------------------------------------------------------
# STEP 3 — EVALUATE
# Multiple metrics give a fuller picture than accuracy alone.
# ---------------------------------------------------------------
def evaluate(model, X_test, y_test, name: str) -> dict:
    """
    Why multiple metrics?

    Accuracy = (TP + TN) / Total
      Misleading on imbalanced data. If 90% of students don't drop
      out, predicting "no dropout" always gives 90% accuracy with
      zero usefulness.

    Precision = TP / (TP + FP)
      "Of the students we flagged at risk, how many truly were?"
      Low precision → many false alarms, wasting intervention resources.

    Recall = TP / (TP + FN)
      "Of all actual dropouts, how many did we catch?"
      Low recall → at-risk students go undetected. In education this
      is the more costly error, so Recall is the priority metric.

    F1 = 2 × (Precision × Recall) / (Precision + Recall)
      Harmonic mean that penalises extreme imbalance between the two.

    ROC-AUC = area under the ROC curve.
      Measures the model's ability to rank a dropout above a
      non-dropout across all classification thresholds.
      0.5 = random guessing; 1.0 = perfect separation.

    predict_proba()[:, 1] returns the probability of class 1 (dropout),
    used for ROC-AUC which needs a continuous score, not a hard label.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_prob),
    }

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")
    print()
    print(classification_report(y_test, y_pred,
                                target_names=["No Dropout", "Dropout"]))
    return metrics


# ---------------------------------------------------------------
# STEP 4 — VISUALISATIONS
# Saved as PNG files for inclusion in the project report.
# ---------------------------------------------------------------
def plot_confusion_matrix(model, X_test, y_test, name: str):
    """
    The confusion matrix shows four outcomes:
      True Negative  (TN): correctly predicted no dropout
      False Positive (FP): predicted dropout, actually stayed  ← false alarm
      False Negative (FN): predicted stayed, actually dropped  ← missed case
      True Positive  (TP): correctly predicted dropout

    For dropout prediction, minimising FN is the priority —
    a missed at-risk student is more harmful than a false alarm.
    """
    cm = confusion_matrix(y_test, model.predict(X_test))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Dropout", "Dropout"],
                yticklabels=["No Dropout", "Dropout"])
    plt.title(f"Confusion Matrix — {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    fname = f"confusion_matrix_{name.replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Saved: {fname}")


def plot_feature_importance(rf_model, feature_names: list):
    """
    Random Forest provides feature_importances_: the mean decrease
    in impurity (Gini) across all trees, for each feature.
    A higher score means that feature is more useful for
    discriminating dropouts from non-dropouts.
    This is useful academically — it tells us WHICH student
    behaviours are the strongest dropout predictors.
    """
    imp_df = (
        pd.DataFrame({"feature": feature_names,
                      "importance": rf_model.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(10)
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(data=imp_df, x="importance", y="feature", palette="viridis")
    plt.title("Top 10 Feature Importances — Random Forest")
    plt.xlabel("Mean Decrease in Impurity")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    print("  Saved: feature_importance.png")


# ---------------------------------------------------------------
# STEP 5 — PERSIST RESULTS TO DATABASE
# Writing predictions back to MySQL closes the pipeline loop:
# Database → ML → Database → Dashboard
# ---------------------------------------------------------------
def save_predictions(model, name: str, X_all_sc, student_ids: list):
    """
    Generates predictions for every student (not just the test set)
    and inserts them into student_predictions.

    ON DUPLICATE KEY UPDATE handles reruns — if a prediction for
    that student+model already exists, it is overwritten rather
    than creating duplicate rows.
    """
    probs = model.predict_proba(X_all_sc)[:, 1]
    labels = model.predict(X_all_sc)

    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        for sid, prob, label in zip(student_ids, probs, labels):
            cursor.execute("""
                INSERT INTO student_predictions
                    (student_id, dropout_probability, dropout_predicted, model_used)
                VALUES (%s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    dropout_probability = VALUES(dropout_probability),
                    dropout_predicted   = VALUES(dropout_predicted),
                    model_used          = VALUES(model_used)
            """, (int(sid), float(round(prob, 4)), int(label), name))
        conn.commit()
        print(f"✅ Predictions ({name}) saved.")
    except Error as e:
        print(f"❌ {e}")
        conn.rollback()
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()


def save_metrics(name: str, metrics: dict):
    """
    Inserts one evaluation row per model into model_evaluation.
    Storing metrics in the DB (not just printed to console) allows
    the dashboard to display them and supports historical tracking.
    """
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO model_evaluation
                (model_name, accuracy, precision_score, recall_score, f1_score, roc_auc)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (name,
              round(metrics["accuracy"],  4),
              round(metrics["precision"], 4),
              round(metrics["recall"],    4),
              round(metrics["f1"],        4),
              round(metrics["roc_auc"],   4)))
        conn.commit()
        print(f"✅ Metrics ({name}) saved.")
    except Error as e:
        print(f"❌ {e}")
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()


# ---------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 50)
    print("  ML Training & Evaluation Pipeline")
    print("=" * 50)

    # 1. Load
    df = load_data()
    if df.empty:
        raise SystemExit("No data found — run 02_generate_data.py first.")

    # 2. Preprocess
    print("\nPreprocessing...")
    X_tr, X_te, y_tr, y_te, scaler, features = preprocess(df)

    # Prepare full-dataset scaled features for generating predictions
    # on every student (not just the 20% test split).
    df_enc = pd.get_dummies(df, columns=["department"], drop_first=True)
    X_all = df_enc.drop(columns=["student_id", "dropout"])
    # Use the same scaler fitted on training data
    X_all_sc = scaler.transform(X_all)
    sids = df["student_id"].tolist()

    # 3. Logistic Regression
    # max_iter=1000: LR uses an iterative solver; more iterations ensure convergence.
    # C=1.0: inverse of regularisation strength — default is a good starting point.
    print("\nTraining Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    lr.fit(X_tr, y_tr)
    lr_metrics = evaluate(lr, X_te, y_te, "Logistic Regression")
    plot_confusion_matrix(lr, X_te, y_te, "Logistic Regression")

    # 4. Random Forest
    # n_estimators=100: number of trees — more trees = more stable predictions.
    # max_depth=10: limits tree depth to prevent overfitting (memorising training data).
    # n_jobs=-1: parallelise training across all available CPU cores.
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10,
                                random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    rf_metrics = evaluate(rf, X_te, y_te, "Random Forest")
    plot_confusion_matrix(rf, X_te, y_te, "Random Forest")
    plot_feature_importance(rf, features)

    # 5. Persist results
    print("\nSaving to database...")
    save_predictions(lr, "LogisticRegression", X_all_sc, sids)
    save_predictions(rf, "RandomForest",       X_all_sc, sids)
    save_metrics("LogisticRegression", lr_metrics)
    save_metrics("RandomForest",       rf_metrics)

    print("\n✅ Pipeline complete. Run: streamlit run 04_dashboard.py")
