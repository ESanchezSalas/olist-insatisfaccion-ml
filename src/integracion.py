"""
integracion.py
--------------
Capa de integración de datos: une las 9 tablas del dataset público de Olist
(Brazilian E-Commerce) en una tabla analítica a nivel de PEDIDO.

Unidad de análisis : 1 fila = 1 pedido entregado que tiene reseña.
Variable objetivo  : insatisfecho = 1 si review_score <= 2, 0 en otro caso.
Momento de predicción: el día en que el pedido se entrega al cliente
                       (antes de que el cliente escriba la reseña).

Todas las variables se construyen con información disponible en ese momento
para evitar fuga de información (data leakage).
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

FECHAS_PEDIDO = [
    "order_purchase_timestamp", "order_approved_at",
    "order_delivered_carrier_date", "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


# ---------------------------------------------------------------------------
# 1. Carga
# ---------------------------------------------------------------------------
def cargar_tablas(raw_dir: Path = RAW) -> dict:
    """Lee los 9 CSV de Olist y devuelve un diccionario de DataFrames."""
    t = {
        "orders": pd.read_csv(raw_dir / "olist_orders_dataset.csv", parse_dates=FECHAS_PEDIDO),
        "reviews": pd.read_csv(raw_dir / "olist_order_reviews_dataset.csv",
                               parse_dates=["review_creation_date", "review_answer_timestamp"]),
        "items": pd.read_csv(raw_dir / "olist_order_items_dataset.csv"),
        "payments": pd.read_csv(raw_dir / "olist_order_payments_dataset.csv"),
        "products": pd.read_csv(raw_dir / "olist_products_dataset.csv"),
        "customers": pd.read_csv(raw_dir / "olist_customers_dataset.csv"),
        "sellers": pd.read_csv(raw_dir / "olist_sellers_dataset.csv"),
        "geo": pd.read_csv(raw_dir / "olist_geolocation_dataset.csv"),
        "cat_trad": pd.read_csv(raw_dir / "product_category_name_translation.csv"),
    }
    return t


# ---------------------------------------------------------------------------
# 2. Utilidades
# ---------------------------------------------------------------------------
def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _geo_por_zip(geo: pd.DataFrame) -> pd.DataFrame:
    """Un punto (lat, lng mediana) por prefijo de código postal.
    Se filtran coordenadas fuera de Brasil (errores conocidos del dataset)."""
    g = geo[geo.geolocation_lat.between(-34, 6) & geo.geolocation_lng.between(-74, -34)]
    return (g.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
              .median().rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"}))


# ---------------------------------------------------------------------------
# 3. Construcción de la tabla analítica
# ---------------------------------------------------------------------------
def construir_dataset(t: dict) -> pd.DataFrame:
    orders, reviews, items = t["orders"], t["reviews"], t["items"]

    # --- 3.1 Reseñas: una por pedido (la más reciente) -> variable objetivo
    rev = (reviews.sort_values("review_answer_timestamp")
                  .drop_duplicates("order_id", keep="last")
                  [["order_id", "review_score", "review_creation_date", "review_answer_timestamp"]])

    # --- 3.2 Pedidos entregados con fecha de entrega
    o = orders[(orders.order_status == "delivered") & orders.order_delivered_customer_date.notna()].copy()
    o = o.merge(rev, on="order_id", how="inner")
    o = o.merge(t["customers"], on="customer_id", how="left")

    # --- 3.3 Ítems + productos + vendedores (agregados a nivel pedido)
    prod = t["products"].merge(t["cat_trad"], on="product_category_name", how="left")
    prod["categoria"] = prod.product_category_name_english.fillna(prod.product_category_name)
    prod["volumen_cm3"] = prod.product_length_cm * prod.product_height_cm * prod.product_width_cm
    it = items.merge(prod, on="product_id", how="left").merge(t["sellers"], on="seller_id", how="left")

    agg_items = it.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_productos=("product_id", "nunique"),
        n_vendedores=("seller_id", "nunique"),
        precio_total=("price", "sum"),
        flete_total=("freight_value", "sum"),
        peso_total_g=("product_weight_g", "sum"),
        volumen_total_cm3=("volumen_cm3", "sum"),
    )
    # Ítem principal (el de mayor precio) -> atributos de producto y vendedor
    principal = (it.sort_values(["order_id", "price"], ascending=[True, False])
                   .drop_duplicates("order_id")
                   [["order_id", "seller_id", "categoria", "product_photos_qty",
                     "product_description_lenght", "product_name_lenght",
                     "seller_zip_code_prefix", "seller_state", "shipping_limit_date"]]
                   .rename(columns={"product_photos_qty": "n_fotos",
                                    "product_description_lenght": "largo_descripcion",
                                    "product_name_lenght": "largo_nombre"}))
    principal["shipping_limit_date"] = pd.to_datetime(principal.shipping_limit_date)
    o = o.merge(agg_items, on="order_id", how="left").merge(principal, on="order_id", how="left")

    # --- 3.4 Pagos
    pay = t["payments"]
    tipo_principal = (pay.sort_values(["order_id", "payment_value"], ascending=[True, False])
                         .drop_duplicates("order_id")[["order_id", "payment_type"]]
                         .rename(columns={"payment_type": "tipo_pago"}))
    agg_pay = pay.groupby("order_id").agg(
        valor_pagado=("payment_value", "sum"),
        n_cuotas=("payment_installments", "max"),
        n_medios_pago=("payment_sequential", "max"),
    ).reset_index().merge(tipo_principal, on="order_id")
    o = o.merge(agg_pay, on="order_id", how="left")

    # --- 3.5 Geolocalización: distancia vendedor-cliente
    gz = _geo_por_zip(t["geo"])
    o = o.merge(gz, left_on="customer_zip_code_prefix", right_index=True, how="left") \
         .rename(columns={"lat": "lat_cliente", "lng": "lng_cliente"})
    o = o.merge(gz, left_on="seller_zip_code_prefix", right_index=True, how="left") \
         .rename(columns={"lat": "lat_vendedor", "lng": "lng_vendedor"})
    o["distancia_km"] = _haversine_km(o.lat_cliente, o.lng_cliente, o.lat_vendedor, o.lng_vendedor)
    o["mismo_estado"] = (o.customer_state == o.seller_state).astype(int)

    # --- 3.6 Tiempos logísticos (en días)
    d = lambda a, b: (o[a] - o[b]).dt.total_seconds() / 86400
    o["dias_entrega_real"] = d("order_delivered_customer_date", "order_purchase_timestamp")
    o["dias_entrega_estimada"] = d("order_estimated_delivery_date", "order_purchase_timestamp")
    o["dias_retraso"] = d("order_delivered_customer_date", "order_estimated_delivery_date")
    o["entregado_tarde"] = (o.dias_retraso > 0).astype(int)
    o["horas_aprobacion"] = d("order_approved_at", "order_purchase_timestamp") * 24
    o["dias_a_transportadora"] = d("order_delivered_carrier_date", "order_purchase_timestamp")
    o["despacho_tardio_vendedor"] = (o.order_delivered_carrier_date > o.shipping_limit_date).astype(int)

    # --- 3.7 Calendario de compra
    o["mes_compra"] = o.order_purchase_timestamp.dt.month
    o["dia_semana_compra"] = o.order_purchase_timestamp.dt.dayofweek
    o["hora_compra"] = o.order_purchase_timestamp.dt.hour

    # --- 3.8 Historial del cliente (solo compras ANTERIORES)
    todas = orders.merge(t["customers"][["customer_id", "customer_unique_id"]], on="customer_id")
    todas = todas.sort_values("order_purchase_timestamp")
    todas["compras_previas_cliente"] = todas.groupby("customer_unique_id").cumcount()
    o = o.merge(todas[["order_id", "compras_previas_cliente"]], on="order_id", how="left")

    # --- 3.9 Historial del vendedor (solo reseñas publicadas ANTES de la compra)
    o = _historial_vendedor(o, it, rev)

    # --- 3.10 Variable objetivo
    o["insatisfecho"] = (o.review_score <= 2).astype(int)
    return o.reset_index(drop=True)


def _historial_vendedor(o, it, rev, prior_n=20):
    """Pedidos previos y tasa de malas reseñas previa del vendedor principal.
    Usa merge_asof para tomar solo reseñas respondidas antes de la compra.
    La tasa se suaviza hacia la media global (prior bayesiano) para vendedores nuevos."""
    ev = (it[["order_id", "seller_id"]].drop_duplicates()
            .merge(rev[["order_id", "review_score", "review_answer_timestamp"]], on="order_id")
            .sort_values("review_answer_timestamp"))
    ev["mala"] = (ev.review_score <= 2).astype(int)
    ev["n_prev"] = ev.groupby("seller_id").cumcount() + 1
    ev["malas_prev"] = ev.groupby("seller_id")["mala"].cumsum()
    media = ev.mala.mean()

    q = o[["order_id", "seller_id", "order_purchase_timestamp"]].sort_values("order_purchase_timestamp")
    m = pd.merge_asof(q, ev[["seller_id", "review_answer_timestamp", "n_prev", "malas_prev"]],
                      left_on="order_purchase_timestamp", right_on="review_answer_timestamp",
                      by="seller_id", direction="backward", allow_exact_matches=False)
    m["n_prev"] = m.n_prev.fillna(0)
    m["malas_prev"] = m.malas_prev.fillna(0)
    m["resenas_previas_vendedor"] = m.n_prev
    m["tasa_mala_previa_vendedor"] = (m.malas_prev + prior_n * media) / (m.n_prev + prior_n)
    return o.merge(m[["order_id", "resenas_previas_vendedor", "tasa_mala_previa_vendedor"]],
                   on="order_id", how="left")


if __name__ == "__main__":
    df = construir_dataset(cargar_tablas())
    out = RAW.parent / "processed" / "olist_pedidos.parquet"
    df.to_parquet(out, index=False)
    print(df.shape, "->", out)
    print(df.insatisfecho.value_counts(normalize=True))
