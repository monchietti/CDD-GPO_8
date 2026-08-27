import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests


DATASET_ENTRADA = Path("ml-25m/dataset_ultimo_1m_ampliado.csv")
LINKS = Path("ml-25m/links.csv")
CACHE_TMDB = Path("ml-25m/tmdb_cache.jsonl")
DATASET_SALIDA = Path("ml-25m/dataset_ultimo_1m_tmdb.csv")


def cargar_cache(ruta: Path) -> dict[int, dict]:
    cache = {}
    if not ruta.exists():
        return cache

    with ruta.open("r", encoding="utf-8") as archivo:
        for numero_linea, linea in enumerate(archivo, start=1):
            if not linea.strip():
                continue
            try:
                registro = json.loads(linea)
                cache[int(registro["tmdbId"])] = registro
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                print(f"Cache ignorada en linea {numero_linea}: {error}")
    return cache


def guardar_en_cache(ruta: Path, registro: dict) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(registro, ensure_ascii=False) + "\n")


def consultar_tmdb(
    session: requests.Session,
    tmdb_id: int,
    intentos: int = 5,
) -> dict:
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    params = {"append_to_response": "credits"}

    for intento in range(intentos):
        respuesta = session.get(url, params=params, timeout=30)

        if respuesta.status_code == 404:
            return {
                "tmdbId": tmdb_id,
                "runtime": None,
                "budget": None,
                "revenue": None,
                "has_collection": None,
                "director_ids": [],
                "cast_ids": [],
            }

        if respuesta.status_code == 429:
            espera = int(respuesta.headers.get("Retry-After", 2))
            time.sleep(espera)
            continue

        if respuesta.status_code >= 500:
            time.sleep(2 ** intento)
            continue

        respuesta.raise_for_status()
        pelicula = respuesta.json()
        creditos = pelicula.get("credits", {})
        equipo = creditos.get("crew", [])
        elenco = sorted(
            creditos.get("cast", []),
            key=lambda persona: persona.get("order", 10**9),
        )

        return {
            "tmdbId": tmdb_id,
            "runtime": pelicula.get("runtime"),
            "budget": pelicula.get("budget"),
            "revenue": pelicula.get("revenue"),
            "has_collection": int(
                pelicula.get("belongs_to_collection") is not None
            ),
            "director_ids": list({
                int(persona["id"])
                for persona in equipo
                if persona.get("job") == "Director" and persona.get("id")
            }),
            "cast_ids": [
                int(persona["id"])
                for persona in elenco
                if persona.get("id")
            ],
        }

    raise requests.RequestException(
        f"TMDB no respondio correctamente para tmdbId={tmdb_id}"
    )


def descargar_datos_tmdb(
    peliculas: pd.DataFrame,
    cache: dict[int, dict],
    ruta_cache: Path,
) -> dict[int, dict]:
    token = os.environ.get("TMDB_ACCESS_TOKEN")
    faltantes = sorted(
        set(peliculas["tmdbId"].astype(int)) - set(cache)
    )

    if not faltantes:
        print("La cache de TMDB ya contiene todas las peliculas.")
        return cache

    if not token:
        raise RuntimeError(
            "Falta TMDB_ACCESS_TOKEN. Configuralo en PowerShell con: "
            '$env:TMDB_ACCESS_TOKEN="TU_TOKEN"'
        )

    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {token}",
        "accept": "application/json",
    })

    total = len(faltantes)
    for posicion, tmdb_id in enumerate(faltantes, start=1):
        try:
            registro = consultar_tmdb(session, tmdb_id)
            guardar_en_cache(ruta_cache, registro)
            cache[tmdb_id] = registro
        except requests.RequestException as error:
            print(f"Error temporal en tmdbId={tmdb_id}: {error}")

        if posicion % 100 == 0 or posicion == total:
            print(f"Peliculas consultadas: {posicion}/{total}")

    return cache


def crear_relacion_personas(
    peliculas_tmdb: pd.DataFrame,
    columna_personas: str,
) -> pd.DataFrame:
    registros = []
    for fila in peliculas_tmdb.itertuples(index=False):
        for orden, persona_id in enumerate(getattr(fila, columna_personas)):
            registros.append({
                "movieId": fila.movieId,
                "personId": persona_id,
                "orden": orden,
            })
    return pd.DataFrame(registros, columns=["movieId", "personId", "orden"])


def rating_persona_excluyendo_pelicula(
    relaciones: pd.DataFrame,
    estadisticas_pelicula: pd.DataFrame,
) -> pd.DataFrame:
    if relaciones.empty:
        return relaciones.assign(rating_persona=pd.Series(dtype=float))

    detalle = relaciones.merge(
        estadisticas_pelicula,
        on="movieId",
        how="left",
        validate="many_to_one",
    )
    totales = (
        detalle.groupby("personId", as_index=False)
        .agg(
            suma_persona=("rating_sum", "sum"),
            cantidad_persona=("rating_count", "sum"),
        )
    )
    detalle = detalle.merge(
        totales,
        on="personId",
        how="left",
        validate="many_to_one",
    )

    cantidad_sin_pelicula = (
        detalle["cantidad_persona"] - detalle["rating_count"]
    )
    suma_sin_pelicula = detalle["suma_persona"] - detalle["rating_sum"]
    detalle["rating_persona"] = np.where(
        cantidad_sin_pelicula > 0,
        suma_sin_pelicula / cantidad_sin_pelicula,
        np.nan,
    )
    return detalle[["movieId", "personId", "orden", "rating_persona"]]


def calcular_features_personas(
    dataset: pd.DataFrame,
    peliculas_tmdb: pd.DataFrame,
) -> pd.DataFrame:
    estadisticas_pelicula = (
        dataset.groupby("movieId", as_index=False)["rating"]
        .agg(rating_sum="sum", rating_count="count")
    )

    directores = crear_relacion_personas(peliculas_tmdb, "director_ids")
    actores = crear_relacion_personas(peliculas_tmdb, "cast_ids")

    ratings_directores = rating_persona_excluyendo_pelicula(
        directores,
        estadisticas_pelicula,
    )
    ratings_actores = rating_persona_excluyendo_pelicula(
        actores,
        estadisticas_pelicula,
    )

    promedio_director = (
        ratings_directores.groupby("movieId", as_index=False)["rating_persona"]
        .mean()
        .rename(columns={"rating_persona": "promedio_rating_director"})
    )
    promedio_elenco = (
        ratings_actores.groupby("movieId", as_index=False)["rating_persona"]
        .mean()
        .rename(columns={"rating_persona": "promedio_rating_elenco"})
    )
    promedio_top3 = (
        ratings_actores[ratings_actores["orden"] < 3]
        .groupby("movieId", as_index=False)["rating_persona"]
        .mean()
        .rename(columns={"rating_persona": "promedio_rating_top3_actores"})
    )

    return (
        peliculas_tmdb[[
            "movieId",
            "runtime",
            "budget",
            "revenue",
            "has_collection",
        ]]
        .merge(promedio_director, on="movieId", how="left")
        .merge(promedio_elenco, on="movieId", how="left")
        .merge(promedio_top3, on="movieId", how="left")
    )


def construir_dataset() -> None:
    dataset = pd.read_csv(DATASET_ENTRADA)
    links = pd.read_csv(LINKS, dtype={"tmdbId": "Int64"})
    peliculas = (
        dataset[["movieId"]]
        .drop_duplicates()
        .merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
        .dropna(subset=["tmdbId"])
    )
    peliculas["tmdbId"] = peliculas["tmdbId"].astype(int)

    print(f"Peliculas unicas con tmdbId: {len(peliculas)}")
    cache = descargar_datos_tmdb(
        peliculas,
        cargar_cache(CACHE_TMDB),
        CACHE_TMDB,
    )

    registros = []
    for fila in peliculas.itertuples(index=False):
        datos = cache.get(int(fila.tmdbId))
        if datos:
            registros.append({"movieId": fila.movieId, **datos})

    peliculas_tmdb = pd.DataFrame(registros)
    features = calcular_features_personas(dataset, peliculas_tmdb)

    features["runtime"] = pd.to_numeric(features["runtime"], errors="coerce")
    features["budget"] = pd.to_numeric(features["budget"], errors="coerce")
    features["revenue"] = pd.to_numeric(features["revenue"], errors="coerce")

    # TMDB usa 0 cuando presupuesto o recaudacion son desconocidos.
    features[["budget", "revenue"]] = features[["budget", "revenue"]].replace(
        0, np.nan
    )
    features["roi"] = np.where(
        features["budget"].notna() & features["revenue"].notna(),
        (features["revenue"] - features["budget"]) / features["budget"],
        np.nan,
    )

    resultado = dataset.merge(
        features,
        on="movieId",
        how="left",
        validate="many_to_one",
    )
    resultado.to_csv(DATASET_SALIDA, index=False)

    columnas_nuevas = [
        "promedio_rating_director",
        "promedio_rating_elenco",
        "promedio_rating_top3_actores",
        "runtime",
        "budget",
        "revenue",
        "roi",
        "has_collection",
    ]
    print(f"Dataset guardado en: {DATASET_SALIDA}")
    print(f"Dimensiones: {resultado.shape}")
    print(resultado[columnas_nuevas].notna().sum())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enriquece el ultimo millon de ratings con TMDB.",
    )
    parser.parse_args()
    construir_dataset()


if __name__ == "__main__":
    main()
