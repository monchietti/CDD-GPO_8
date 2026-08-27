import os
import requests

token = os.environ["TMDB_ACCESS_TOKEN"]

url = "https://api.themoviedb.org/3/movie/862"

headers = {
    "Authorization": f"Bearer {token}",
    "accept": "application/json",
}

params = {
    "language": "es-AR",
}

response = requests.get(
    url,
    headers=headers,
    params=params,
    timeout=30,
)

response.raise_for_status()
pelicula = response.json()

print(pelicula["title"])
print(pelicula["runtime"])
print(pelicula["vote_average"])
print(pelicula["budget"])
print(pelicula["revenue"])