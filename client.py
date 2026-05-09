import requests

URL = "http://127.0.0.1:8000/predict"

payload = {
    "MedInc": 8.3,
    "HouseAge": 41.0,
    "AveRooms": 6.98,
    "AveBedrms": 1.02,
    "Population": 322.0,
    "AveOccup": 2.55,
    "Latitude": 37.88,
    "Longitude": -122.23,
}

try:
    response = requests.post(URL, json=payload, timeout=5)
    response.raise_for_status()
except requests.exceptions.ConnectionError:
    raise SystemExit("Serwer nie odpowiada — czy uvicorn jest uruchomiony?")
except requests.exceptions.HTTPError as e:
    raise SystemExit(f"Błąd HTTP {e.response.status_code}: {e.response.text}")

data = response.json()
print(f"Status:           {response.status_code}")
print(f"Predykcja (raw):  {data['predicted_target']:.4f}  (w 100k USD)")
print(f"Wartość domu:     ${data['predicted_value_usd']:,.2f}")