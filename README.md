# MTech MLOps Assignment — Iris example

1. Install deps: `pip install -r requirements.txt` or use `./run_local.sh`.
2. Prepare data & train: `python src/data_preprocessing.py && python src/train.py`
3. Run API: `python src/predict_api.py` OR `docker build -t iris-api . && docker run -p 8000:8000 iris-api`
4. Test prediction:
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"data":[{"sepal length (cm)":5.1,"sepal width (cm)":3.5,"petal length (cm)":1.4,"petal width (cm)":0.2}]}'
