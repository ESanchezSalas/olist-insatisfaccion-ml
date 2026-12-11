"""
eda.py
------
Análisis exploratorio (EDA) de la tabla integrada a nivel pedido.
Genera las figuras en reports/figures/ y devuelve un resumen de hallazgos.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
FIG = BASE / "reports" / "figures"

# Paleta (validada para daltonismo) y tinta de texto
AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID, EJE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": EJE, "axes.labelcolor": TXT2, "axes.titlecolor": TXT,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def _barras_tasa(ax, etiquetas, tasas, n, media, titulo, xlabel, resaltar=None):
    colores = [NARANJA if (resaltar is not None and resaltar(t)) else AZUL for t in tasas]
    x = np.arange(len(tasas))
    ax.bar(x, np.array(tasas) * 100, color=colores, width=0.62, edgecolor="white", linewidth=2)
    ax.axhline(media * 100, color=TXT2, ls="--", lw=1, label=f"Promedio general {media:.1%}")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TXT2)
    for i, t in enumerate(tasas):
        ax.text(i, t * 100 + 1, f"{t:.0%}", ha="center", color=TXT, fontsize=10, fontweight="bold")
    etiquetas = [f"{e}\n(n={k:,})" for e, k in zip(etiquetas, n)]
    ax.set_xticks(x, etiquetas)
    ax.set_title(titulo)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("% clientes insatisfechos")
    ax.grid(axis="x", visible=False)


def tasa_por(df, col, bins=None, labels=None):
    s = pd.cut(df[col], bins=bins, labels=labels) if bins is not None else df[col]
    g = df.groupby(s, observed=True)["insatisfecho"].agg(["mean", "size"])
    return g


def generar_figuras(df: pd.DataFrame) -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    media = df.insatisfecho.mean()
    res = {"n_pedidos": len(df), "tasa_insatisfaccion": media}

    # 1. Distribución de la calificación
    fig, ax = plt.subplots(figsize=(7, 4))
    vc = df.review_score.value_counts().sort_index()
    ax.bar(vc.index, vc.values / len(df) * 100, color=[NARANJA, NARANJA, AZUL, AZUL, AZUL],
           width=0.62, edgecolor="white", linewidth=2)
    for k, v in vc.items():
        ax.text(k, v / len(df) * 100 + 1, f"{v / len(df):.1%}", ha="center", color=TXT, fontsize=10)
    ax.set_xticks(vc.index, [f"{i} ★" for i in vc.index])
    ax.set_title(f"Calificación de la reseña  (naranja = insatisfecho, {media:.1%})")
    ax.set_ylabel("% de pedidos"); ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "01_distribucion_calificacion.png"); plt.close(fig)

    # 2. Retraso en la entrega
    bins = [-np.inf, -10, -5, 0, 3, 7, 14, np.inf]
    labs = ["≥10 días\nantes", "5-10\nantes", "0-5\nantes", "1-3\ntarde", "4-7\ntarde", "8-14\ntarde", ">14\ntarde"]
    g = tasa_por(df, "dias_retraso", bins, labs)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    _barras_tasa(ax, g.index, g["mean"], g["size"], media,
                 "El retraso dispara la insatisfacción", "Entrega frente a la fecha prometida",
                 resaltar=lambda t: t > media)
    fig.savefig(FIG / "02_insatisfaccion_por_retraso.png"); plt.close(fig)
    t_tarde = df.groupby("entregado_tarde").insatisfecho.mean()
    res["tasa_a_tiempo"], res["tasa_tarde"] = t_tarde[0], t_tarde[1]
    res["pct_tarde"] = df.entregado_tarde.mean()

    # 3. Número de vendedores en el pedido
    df2 = df.assign(vend=np.where(df.n_vendedores >= 2, "2 o más", "1"),
                    items=pd.cut(df.n_items, [0, 1, 2, np.inf], labels=["1", "2", "3 o más"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    g = df2.groupby("vend").insatisfecho.agg(["mean", "size"])
    _barras_tasa(axes[0], g.index, g["mean"], g["size"], media, "Vendedores en el pedido", "",
                 resaltar=lambda t: t > media)
    g = df2.groupby("items", observed=True).insatisfecho.agg(["mean", "size"])
    _barras_tasa(axes[1], g.index, g["mean"], g["size"], media, "Ítems en el pedido", "",
                 resaltar=lambda t: t > media)
    fig.tight_layout(); fig.savefig(FIG / "03_insatisfaccion_por_vendedores_items.png"); plt.close(fig)
    res["tasa_multivendedor"] = df[df.n_vendedores >= 2].insatisfecho.mean()

    # 4. Historial del vendedor
    q = pd.qcut(df.tasa_mala_previa_vendedor, 5, labels=["Q1\n(mejores)", "Q2", "Q3", "Q4", "Q5\n(peores)"])
    g = df.groupby(q, observed=True).insatisfecho.agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _barras_tasa(ax, g.index, g["mean"], g["size"], media,
                 "Los vendedores con malas reseñas previas repiten",
                 "Quintil de la tasa de malas reseñas previas del vendedor",
                 resaltar=lambda t: t > media)
    fig.savefig(FIG / "04_insatisfaccion_por_historial_vendedor.png"); plt.close(fig)
    res["tasa_q1_vendedor"], res["tasa_q5_vendedor"] = g["mean"].iloc[0], g["mean"].iloc[-1]

    # 5. Estado del cliente (10 con más pedidos)
    top = df.customer_state.value_counts().head(10).index
    g = (df[df.customer_state.isin(top)].groupby("customer_state").insatisfecho
           .agg(["mean", "size"]).sort_values("mean"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    col = [NARANJA if m > media else AZUL for m in g["mean"]]
    ax.barh(g.index, g["mean"] * 100, color=col, height=0.62, edgecolor="white", linewidth=2)
    ax.axvline(media * 100, color=TXT2, ls="--", lw=1)
    for i, m in enumerate(g["mean"]):
        ax.text(m * 100 + 0.3, i, f"{m:.1%}", va="center", color=TXT, fontsize=9)
    ax.set_title("Insatisfacción por estado del cliente (top 10 en volumen)")
    ax.set_xlabel("% clientes insatisfechos"); ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "05_insatisfaccion_por_estado.png"); plt.close(fig)
    res["estado_max"] = (g["mean"].idxmax(), g["mean"].max())
    res["estado_min"] = (g["mean"].idxmin(), g["mean"].min())

    # 6. Correlación de variables numéricas con el objetivo
    num = ["dias_retraso", "dias_entrega_real", "entregado_tarde", "despacho_tardio_vendedor",
           "tasa_mala_previa_vendedor", "n_vendedores", "n_items", "dias_a_transportadora",
           "flete_total", "distancia_km", "precio_total", "n_cuotas", "n_fotos",
           "dias_entrega_estimada", "compras_previas_cliente", "mismo_estado", "resenas_previas_vendedor"]
    corr = df[num + ["insatisfecho"]].corr(method="spearman")["insatisfecho"].drop("insatisfecho")
    corr = corr.reindex(corr.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(corr.index, corr.values, color=[NARANJA if v > 0 else AZUL for v in corr.values],
            height=0.62, edgecolor="white", linewidth=1.5)
    ax.axvline(0, color=EJE, lw=1)
    ax.set_title("Correlación (Spearman) con la insatisfacción")
    ax.set_xlabel("naranja = aumenta la insatisfacción · azul = la reduce")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "06_correlaciones.png"); plt.close(fig)
    res["correlaciones"] = corr.sort_values(key=abs, ascending=False).round(3).to_dict()

    # 7. Evolución mensual
    m = df.set_index("order_purchase_timestamp").resample("MS").agg(
        mean=("insatisfecho", "mean"), size=("insatisfecho", "size"), tarde=("entregado_tarde", "mean"))
    m = m[m["size"] >= 200]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(m.index, m["mean"] * 100, color=AZUL, lw=2, marker="o", ms=5)
    ax.axhline(media * 100, color=TXT2, ls="--", lw=1)
    ax.set_title("Tasa mensual de insatisfacción (meses con ≥200 pedidos)")
    ax.set_ylabel("% insatisfechos")
    fig.savefig(FIG / "07_evolucion_mensual.png"); plt.close(fig)
    res["mes_pico"] = (m["mean"].idxmax().strftime("%Y-%m"), m["mean"].max())
    res["tarde_mes_pico"] = m.loc[m["mean"].idxmax(), "tarde"]
    res["mes_mas_tardes"] = m["tarde"].idxmax().strftime("%Y-%m")
    return res


if __name__ == "__main__":
    df = pd.read_parquet(BASE / "data" / "processed" / "olist_pedidos.parquet")
    import pprint; pprint.pprint(generar_figuras(df))
