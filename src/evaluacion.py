"""
evaluacion.py
-------------
Gráficos y tablas de la evaluación comparativa de los 3 modelos.
Colores fijos por modelo (paleta validada para daltonismo):
Regresión Logística = azul, LightGBM = naranja, Red Neuronal = aqua.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from eda import TXT, TXT2, EJE  # reutiliza el estilo definido en eda.py

FIG = Path(__file__).resolve().parents[1] / "reports" / "figures"
COLORES = {"Regresión Logística": "#257de0", "LightGBM": "#f47230", "Red Neuronal (MLP)": "#00b894"}
ESTILO = {"Regresión Logística": "-", "LightGBM": "--", "Red Neuronal (MLP)": "-."}


def _guardar(fig, nombre):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / nombre)
    return fig


def tabla_comparativa(resultados: dict) -> pd.DataFrame:
    cols = ["ROC-AUC", "PR-AUC", "F1", "Precisión", "Recall", "Accuracy", "Captura top 10%",
            "Umbral", "Tiempo entrenamiento (s)"]
    return pd.DataFrame(resultados).T[cols].astype(float).round(3)


def curvas_roc_pr(y, probas: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    base = np.mean(y)
    for nombre, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, lw=2, ls=ESTILO[nombre], color=COLORES[nombre], label=nombre)
        axes[1].plot(rc, pr, lw=2, ls=ESTILO[nombre], color=COLORES[nombre], label=nombre)
    axes[0].plot([0, 1], [0, 1], color=EJE, lw=1, ls=":", label="Azar")
    axes[1].axhline(base, color=EJE, lw=1, ls=":", label=f"Azar ({base:.1%})")
    axes[0].set(title="Curva ROC (test)", xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos")
    axes[1].set(title="Curva Precisión-Recall (test)", xlabel="Recall", ylabel="Precisión")
    for a in axes:
        a.legend(frameon=False, fontsize=9, labelcolor=TXT2)
    fig.tight_layout()
    return _guardar(fig, "08_curvas_roc_pr.png")


def barras_metricas(tabla: pd.DataFrame):
    mets = ["ROC-AUC", "PR-AUC", "F1", "Precisión", "Recall", "Captura top 10%"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(mets)); w = 0.26
    for i, nombre in enumerate(tabla.index):
        vals = tabla.loc[nombre, mets].values
        b = ax.bar(x + (i - 1) * w, vals, w - 0.02, color=COLORES[nombre], label=nombre,
                   edgecolor="white", linewidth=2)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=TXT)
    ax.set_xticks(x, mets); ax.set_ylim(0, 1)
    ax.set_title("Comparación de métricas en el conjunto de prueba")
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9, labelcolor=TXT2)
    ax.grid(axis="x", visible=False)
    return _guardar(fig, "09_comparacion_metricas.png")


def matrices_confusion(resultados: dict):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (nombre, r) in zip(axes, resultados.items()):
        m = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]], dtype=float)
        ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                frac = m[i, j] / m[i].sum()
                ax.text(j, i, f"{int(m[i, j]):,}\n({frac:.0%})", ha="center", va="center",
                        color="white" if frac > 0.6 else TXT, fontsize=10)
        ax.set_xticks([0, 1], ["Satisfecho", "Insatisfecho"])
        ax.set_yticks([0, 1], ["Satisfecho", "Insatisfecho"])
        ax.set_xlabel("Predicción"); ax.set_ylabel("Real")
        ax.set_title(nombre, fontsize=11); ax.grid(False)
    fig.suptitle("Matrices de confusión (test, umbral óptimo F1)", x=0.01, ha="left",
                 fontweight="bold", color=TXT)
    fig.tight_layout()
    return _guardar(fig, "10_matrices_confusion.png")


def curva_captura(y, probas: dict):
    """Curva de ganancia acumulada: % de insatisfechos capturados al contactar el top X % de riesgo."""
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    pct = np.linspace(0, 1, 101)
    for nombre, p in probas.items():
        orden = y[np.argsort(-p)]
        cum = np.concatenate([[0], np.cumsum(orden)]) / y.sum()
        idx = (pct * len(y)).astype(int)
        ax.plot(pct * 100, cum[idx] * 100, lw=2, ls=ESTILO[nombre], color=COLORES[nombre], label=nombre)
    ax.plot([0, 100], [0, 100], color=EJE, ls=":", lw=1, label="Sin modelo (azar)")
    ax.axvline(10, color=TXT2, lw=0.8, ls="--")
    ax.set(title="¿Cuántos insatisfechos capturamos contactando el top X %?",
           xlabel="% de pedidos contactados (ordenados por riesgo)", ylabel="% de insatisfechos capturados")
    ax.legend(frameon=False, fontsize=9, labelcolor=TXT2, loc="lower right")
    return _guardar(fig, "11_curva_captura.png")


def importancia_lightgbm(modelo, nombres, top=15):
    imp = pd.Series(modelo.booster_.feature_importance("gain"), index=nombres)
    imp = (imp / imp.sum()).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(imp.index, imp.values * 100, color=COLORES["LightGBM"], height=0.62,
            edgecolor="white", linewidth=1.5)
    for i, v in enumerate(imp.values):
        ax.text(v * 100 + 0.3, i, f"{v:.1%}", va="center", fontsize=9, color=TXT)
    ax.set(title=f"LightGBM: {top} variables más importantes (ganancia)", xlabel="% de la ganancia total")
    ax.grid(axis="y", visible=False)
    _guardar(fig, "12_importancia_lightgbm.png")
    return imp.sort_values(ascending=False)


def coeficientes_logistica(modelo, nombres, top=12):
    c = pd.Series(modelo.coef_[0], index=nombres)
    c = c.reindex(c.abs().sort_values().tail(top).index)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(c.index, c.values, color=["#f47230" if v > 0 else "#257de0" for v in c.values],
            height=0.62, edgecolor="white", linewidth=1.5)
    ax.axvline(0, color=EJE, lw=1)
    ax.set(title="Regresión Logística: coeficientes más fuertes",
           xlabel="naranja = aumenta el riesgo · azul = lo reduce (variables estandarizadas)")
    ax.grid(axis="y", visible=False)
    _guardar(fig, "13_coeficientes_logistica.png")
    return c.sort_values(key=abs, ascending=False)


def curva_aprendizaje_mlp(hist: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ep = np.arange(1, len(hist) + 1)
    axes[0].plot(ep, hist["loss"], color="#257de0", lw=2, label="Entrenamiento")
    axes[0].plot(ep, hist["val_loss"], color="#f47230", lw=2, ls="--", label="Validación")
    axes[0].set(title="Red neuronal: pérdida (log-loss ponderada)", xlabel="Época")
    axes[1].plot(ep, hist["pr_auc"], color="#257de0", lw=2, label="Entrenamiento")
    axes[1].plot(ep, hist["val_pr_auc"], color="#f47230", lw=2, ls="--", label="Validación")
    mejor = int(hist["val_pr_auc"].idxmax()) + 1
    axes[1].axvline(mejor, color=TXT2, lw=0.8, ls=":")
    axes[1].text(mejor + 0.5, hist["val_pr_auc"].min(), f"mejor época = {mejor}", color=TXT2, fontsize=9)
    axes[1].set(title="Red neuronal: PR-AUC", xlabel="Época")
    for a in axes:
        a.legend(frameon=False, fontsize=9, labelcolor=TXT2)
    fig.tight_layout()
    return _guardar(fig, "14_curva_aprendizaje_mlp.png")
