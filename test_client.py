import requests

r = requests.post(
    "http://127.0.0.1:8000/predict",
    json={
        "data": [
            {
                "sepal_length_cm": 5.1,
                "sepal_width_cm": 3.5,
                "petal_length_cm": 1.4,
                "petal_width_cm": 0.2
            }
        ]
    }
)

print(r.json())
