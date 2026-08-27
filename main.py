import pandas as pd


RATINGS_ORIGINALES = "ml-25m/ratings.csv"
RATINGS_ULTIMO_MILLON = "ml-25m/ratings_ultimo_1m.csv"
DATASET_AMPLIADO = "ml-25m/dataset_ultimo_1m_ampliado.csv"
FILAS_DESEADAS = 1_000_000


def obtener_ultimas_filas_csv(ruta: str, cantidad: int) -> pd.DataFrame:
    """Lee un CSV por bloques y conserva sus ultimas `cantidad` filas."""
    bloque_anterior = None
    ultimo_bloque = None

    for bloque in pd.read_csv(ruta, chunksize=cantidad):
        bloque_anterior = ultimo_bloque
        ultimo_bloque = bloque

    if ultimo_bloque is None:
        raise ValueError(f"El archivo {ruta} no contiene registros")

    if len(ultimo_bloque) == cantidad or bloque_anterior is None:
        return ultimo_bloque.tail(cantidad).reset_index(drop=True)

    filas_faltantes = cantidad - len(ultimo_bloque)
    return pd.concat(
        [bloque_anterior.tail(filas_faltantes), ultimo_bloque],
        ignore_index=True,
    )


def main():
    ratings = obtener_ultimas_filas_csv(
        RATINGS_ORIGINALES,
        FILAS_DESEADAS,
    )
    ratings.to_csv(RATINGS_ULTIMO_MILLON, index=False)
    movies = pd.read_csv("ml-25m/movies.csv")

    # Relacionar cada calificación con su película
    dataset = ratings.merge(
        movies,
        on="movieId",
        how="left"
    )

    # Convertir timestamp Unix a fecha
    dataset["fecha"] = pd.to_datetime(
        dataset["timestamp"],
        unit="s",
        utc=True
    )

    # Variables temporales
    dataset["anio_rating"] = dataset["fecha"].dt.year
    dataset["mes_rating"] = dataset["fecha"].dt.month
    dataset["dia_rating"] = dataset["fecha"].dt.day
    dataset["dia_semana"] = dataset["fecha"].dt.dayofweek
    dataset["hora_rating"] = dataset["fecha"].dt.hour
    dataset["es_fin_semana"] = (
        dataset["dia_semana"] >= 5
    ).astype(int)

    # Extraer año del título: "Toy Story (1995)"
    dataset["anio_pelicula"] = pd.to_numeric(
        dataset["title"].str.extract(r"\((\d{4})\)\s*$")[0],
        errors="coerce"
    )

    # Antigüedad de la película al momento de la calificación
    dataset["antiguedad_pelicula"] = (
        dataset["anio_rating"] - dataset["anio_pelicula"]
    )

    # Convertir cada género en una columna binaria
    generos = dataset["genres"].str.get_dummies(sep="|")
    todos_los_generos = movies["genres"].str.get_dummies(sep="|").columns
    generos = generos.reindex(columns=todos_los_generos, fill_value=0)
    generos.columns = [
        "genero_" + columna.lower()
            .replace("'", "")
            .replace("-", "_")
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        for columna in generos.columns
    ]

    dataset = pd.concat([dataset, generos], axis=1)

    # Eliminar columnas intermedias si no son necesarias
    dataset = dataset.drop(columns=["fecha"])

    dataset.to_csv(DATASET_AMPLIADO, index=False)

    print(f"Ratings guardados en: {RATINGS_ULTIMO_MILLON}")
    print(f"Dataset ampliado guardado en: {DATASET_AMPLIADO}")
    print("Dimensiones:", dataset.shape)
    print("Cantidad de columnas:", len(dataset.columns))
    print(dataset.columns.tolist())


if __name__ == "__main__":
    main()
