"""
preprocesamiento.py
-------------------
Capa de limpieza, ingeniería de características y preparación para modelado.

1. limpiar()                -> corrige inconsistencias y crea variables nuevas.
2. dividir()                -> partición estratificada train / validación / test (70/15/15).
3. construir_preprocesador()-> ColumnTransformer de scikit-learn (imputación, winsorización,
                               log, escalado y one-hot), ajustado SOLO con train.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parents[1]
SEED = 42
TARGET = "insatisfecho"

# --- Diccionario de variables del modelo -----------------------------------
NUM_LOG = [  # numéricas sesgadas -> log1p
    "precio_total", "flete_total", "peso_total_g", "volumen_total_cm3",
    "distancia_km", "largo_descripcion", "resenas_previas_vendedor", "horas_aprobacion",
]
NUM = [  # numéricas sin log
    "dias_entrega_real", "dias_entrega_estimada", "dias_retraso", "dias_a_transportadora",
    "n_items", "n_productos", "n_vendedores", "ratio_flete", "n_fotos", "largo_nombre",
    "n_cuotas", "n_medios_pago", "compras_previas_cliente", "tasa_mala_previa_vendedor",
    "hora_compra",
]
BIN = ["entregado_tarde", "despacho_tardio_vendedor", "mismo_estado", "multi_vendedor",
       "entrega_fin_semana", "categoria_faltante"]
CAT = ["tipo_pago", "categoria_top", "customer_state", "seller_state_top", "dia_semana_compra"]
FEATURES = NUM_LOG + NUM + BIN + CAT

TOP_CATEGORIAS = 25
TOP_ESTADOS_VENDEDOR = 8


# ---------------------------------------------------------------------------
# 1. Limpieza + ingeniería de características
# ---------------------------------------------------------------------------
def limpiar(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Devuelve el DataFrame limpio y un log con lo que se corrigió."""
    df = df.copy()
    log = {"filas_iniciales": len(df)}

    # Fechas incoherentes: transportadora antes de la compra o aprobación antes de la compra
    malas_carrier = df.dias_a_transportadora < 0
    log["dias_a_transportadora_negativos -> NaN"] = int(malas_carrier.sum())
    df.loc[malas_carrier, "dias_a_transportadora"] = np.nan
    malas_aprob = df.horas_aprobacion < 0
    log["horas_aprobacion_negativas -> NaN"] = int(malas_aprob.sum())
    df.loc[malas_aprob, "horas_aprobacion"] = np.nan
    # Entrega real antes de la compra (imposible) -> se descarta el pedido
    imposibles = df.dias_entrega_real <= 0
    log["entrega_antes_de_compra (eliminadas)"] = int(imposibles.sum())
    df = df[~imposibles]

    # Precio 0 / pago faltante
    sin_pago = df.tipo_pago.isna()
    log["pedidos_sin_pago (eliminados)"] = int(sin_pago.sum())
    df = df[~sin_pago]
    df["tipo_pago"] = df.tipo_pago.replace({"not_defined": "otro"})

    # Categoría faltante -> bandera + 'sin_categoria'
    df["categoria_faltante"] = df.categoria.isna().astype(int)
    log["categoria_faltante -> 'sin_categoria'"] = int(df.categoria_faltante.sum())
    df["categoria"] = df.categoria.fillna("sin_categoria")

    # Distancia faltante -> mediana del par (estado cliente, estado vendedor)
    falt = df.distancia_km.isna()
    log["distancia_faltante -> mediana por par de estados"] = int(falt.sum())
    med_par = df.groupby(["customer_state", "seller_state"]).distancia_km.transform("median")
    df["distancia_km"] = df.distancia_km.fillna(med_par)

    # --- Variables nuevas
    df["ratio_flete"] = df.flete_total / df.precio_total.clip(lower=1)
    df["multi_vendedor"] = (df.n_vendedores > 1).astype(int)
    df["entrega_fin_semana"] = df.order_delivered_customer_date.dt.dayofweek.isin([5, 6]).astype(int)
    top_cat = df.categoria.value_counts().head(TOP_CATEGORIAS).index
    df["categoria_top"] = df.categoria.where(df.categoria.isin(top_cat), "otras")
    top_sel = df.seller_state.value_counts().head(TOP_ESTADOS_VENDEDOR).index
    df["seller_state_top"] = df.seller_state.where(df.seller_state.isin(top_sel), "otros")
    df["dia_semana_compra"] = df.dia_semana_compra.map(
        dict(enumerate(["lun", "mar", "mie", "jue", "vie", "sab", "dom"])))

    log["filas_finales"] = len(df)
    return df.reset_index(drop=True), log


# ---------------------------------------------------------------------------
# 2. Partición
# ---------------------------------------------------------------------------
def dividir(df: pd.DataFrame):
    """70 % train, 15 % validación (ajuste de la red y del umbral), 15 % test (evaluación final)."""
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


# ---------------------------------------------------------------------------
# 3. Preprocesador
# ---------------------------------------------------------------------------
class Winsorizador(BaseEstimator, TransformerMixin):
    """Recorta valores extremos a los percentiles 1 y 99 aprendidos en train."""
    def __init__(self, inferior=0.01, superior=0.99):
        self.inferior, self.superior = inferior, superior

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.inferior, axis=0)
        self.hi_ = np.nanquantile(X, self.superior, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


def _log1p_pos(X):
    return np.log1p(np.clip(X, 0, None))


def construir_preprocesador() -> ColumnTransformer:
    num_log = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("winsor", Winsorizador()),
        ("log", FunctionTransformer(_log1p_pos, feature_names_out="one-to-one")),
        ("escalar", StandardScaler()),
    ])
    num = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("winsor", Winsorizador()),
        ("escalar", StandardScaler()),
    ])
    cat = Pipeline([
        ("imputar", SimpleImputer(strategy="constant", fill_value="desconocido")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num_log", num_log, NUM_LOG),
        ("num", num, NUM),
        ("bin", "passthrough", BIN),
        ("cat", cat, CAT),
    ], verbose_feature_names_out=False)


if __name__ == "__main__":
    df = pd.read_parquet(BASE / "data" / "processed" / "olist_pedidos.parquet")
    df, log = limpiar(df)
    for k, v in log.items():
        print(f"{k:55s} {v:>8,}")
    X_tr, X_va, X_te, y_tr, y_va, y_te = dividir(df)
    pre = construir_preprocesador().fit(X_tr)
    Xt = pre.transform(X_tr)
    print("train/val/test:", len(X_tr), len(X_va), len(X_te))
    print("tasa objetivo:", round(y_tr.mean(), 4), round(y_va.mean(), 4), round(y_te.mean(), 4))
    print("variables originales:", len(FEATURES), "-> tras one-hot:", Xt.shape[1])
    print("NaN tras preprocesar:", int(np.isnan(Xt).sum()))
    df.to_parquet(BASE / "data" / "processed" / "olist_modelado.parquet", index=False)
