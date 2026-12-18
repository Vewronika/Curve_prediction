import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "db", "data.sqlite3")
TABLE_DATASET = "dataset"
TABLE_CURVE_POINT = "curve_point"
ML_MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "curvepredictor_logistic.joblib")
RANDOM_FOREST_MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "curvepredictor_random_forest.joblib")
GRADIENT_BOOSTING_MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "curvepredictor_gradient_boosting.joblib")
MLP_MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "curvepredictor_mlp.joblib")
ML_MODEL_PATHS = {
    "dummy_prior": os.path.join(BASE_DIR, "artifacts", "curvepredictor_dummy_prior.joblib"),
    "logistic_regression": ML_MODEL_PATH,
    "random_forest": RANDOM_FOREST_MODEL_PATH,
    "gradient_boosting": GRADIENT_BOOSTING_MODEL_PATH,
    "mlp": MLP_MODEL_PATH,
}
# Models trained on the research history tables (train_models.py or the Model Lab page).
TRAINED_MODELS_PATH = os.path.join(BASE_DIR, "artifacts", "ml", "curvepredictor_models.joblib")
HISTORY_DIR = os.path.join(BASE_DIR, "artifacts", "history")
