"""
modelos.py
----------
Capa de modelado: entrenamiento y evaluación de los 3 algoritmos.

  1. Regresión Logística (modelo lineal, línea base interpretable)
  2. LightGBM            (ensamble de árboles con gradient boosting)
  3. Red neuronal MLP    (Keras / TensorFlow, 3 capas ocultas)

Los tres comparten el MISMO preprocesador (ajustado solo con train) para
que la comparación sea justa. El desbalance (12.8 % positivos) se maneja
con pesos de clase, y el umbral de decisión de cada modelo se elige en el
conjunto de validación maximizando F1. El test se usa una sola vez al final.
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
import lightgbm as lgb

SEED = 42


# ---------------------------------------------------------------------------
# Modelo 1: Regresión Logística
# ---------------------------------------------------------------------------
def entrenar_logistica(X_tr, y_tr):
    """Regresión logística con regularización L2. C se ajusta con CV de 5 folds (PR-AUC)."""
    base = LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs")
    grid = GridSearchCV(base, {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]},
                        scoring="average_precision",
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
    grid.fit(X_tr, y_tr)
    return grid.best_estimator_, grid.best_params_, grid.best_score_


# ---------------------------------------------------------------------------
# Modelo 2: LightGBM
# ---------------------------------------------------------------------------
def entrenar_lightgbm(X_tr, y_tr, n_iter=20):
    """Gradient boosting de árboles. Búsqueda aleatoria de hiperparámetros con CV de 3 folds."""
    pos_w = (y_tr == 0).sum() / (y_tr == 1).sum()
    base = lgb.LGBMClassifier(objective="binary", scale_pos_weight=pos_w,
                              random_state=SEED, verbose=-1, n_jobs=-1)
    espacio = {
        "n_estimators": randint(200, 900),
        "learning_rate": loguniform(0.01, 0.1),
        "num_leaves": randint(15, 127),
        "min_child_samples": randint(20, 200),
        "subsample": uniform(0.6, 0.4), "subsample_freq": [1],
        "colsample_bytree": uniform(0.5, 0.5),
        "reg_lambda": loguniform(1e-3, 10),
    }
    busq = RandomizedSearchCV(base, espacio, n_iter=n_iter, scoring="average_precision",
                              cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                              random_state=SEED, n_jobs=1)
    busq.fit(X_tr, y_tr)
    return busq.best_estimator_, busq.best_params_, busq.best_score_


# ---------------------------------------------------------------------------
# Modelo 3: Red neuronal (MLP en Keras)
# ---------------------------------------------------------------------------
def construir_mlp(n_entradas, lr=1e-3):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    modelo = keras.Sequential([
        layers.Input(shape=(n_entradas,)),
        layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.30),
        layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.30),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.20),
        layers.Dense(1, activation="sigmoid"),
    ], name="MLP_insatisfaccion")
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                   loss="binary_crossentropy",
                   metrics=[keras.metrics.AUC(name="roc_auc"),
                            keras.metrics.AUC(curve="PR", name="pr_auc")])
    return modelo


def entrenar_mlp(X_tr, y_tr, X_va, y_va, epocas=150, batch=512):
    """Entrena con pesos de clase y early stopping sobre PR-AUC de validación."""
    from tensorflow import keras
    modelo = construir_mlp(X_tr.shape[1])
    n0, n1 = (y_tr == 0).sum(), (y_tr == 1).sum()
    pesos = {0: len(y_tr) / (2 * n0), 1: len(y_tr) / (2 * n1)}
    cb = [keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=15,
                                        restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5,
                                            patience=5, min_lr=1e-5)]
    hist = modelo.fit(X_tr, np.asarray(y_tr), validation_data=(X_va, np.asarray(y_va)),
                      epochs=epocas, batch_size=batch, class_weight=pesos,
                      callbacks=cb, verbose=0)
    return modelo, pd.DataFrame(hist.history)


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
def predecir_proba(modelo, X):
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return modelo.predict(X, verbose=0, batch_size=4096).ravel()


def umbral_optimo_f1(y, proba):
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(t[i])


def metricas(y, proba, umbral):
    pred = (proba >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    # Captura en el 10 % de pedidos con mayor riesgo (uso de negocio)
    k = int(len(proba) * 0.10)
    top = np.argsort(-proba)[:k]
    captura10 = np.asarray(y)[top].sum() / np.asarray(y).sum()
    return {
        "ROC-AUC": roc_auc_score(y, proba),
        "PR-AUC": average_precision_score(y, proba),
        "F1": f1_score(y, pred),
        "Precisión": precision_score(y, pred),
        "Recall": recall_score(y, pred),
        "Accuracy": accuracy_score(y, pred),
        "Captura top 10%": captura10,
        "Umbral": umbral,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def medir_tiempo(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0
