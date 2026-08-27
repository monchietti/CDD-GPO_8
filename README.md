# MovieLens: enriquecimiento con TMDB

El dataset base del ultimo millon se genera con:

```powershell
uv run python main.py
```

Para agregar runtime, presupuesto, recaudacion, ROI, pertenencia a una
coleccion y promedios historicos del director y del elenco:

```powershell
$env:TMDB_ACCESS_TOKEN="TU_API_READ_ACCESS_TOKEN"
uv run python enrich_tmdb.py
```

El proceso guarda cada respuesta en `ml-25m/tmdb_cache.jsonl`, por lo que se
puede interrumpir y reanudar sin volver a consultar las peliculas ya obtenidas.
El archivo final es `ml-25m/dataset_ultimo_1m_tmdb.csv`.

Los promedios de directores y actores se calculan con ratings de las otras
peliculas en las que participaron. La pelicula de la fila se excluye del
historial de la persona para evitar usar directamente su propio rating.
