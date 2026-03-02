import os


PROJECT_TITLE = "CO2 Emission Prediction System"

TEXT_COLUMN = (
    "Make, Model, Vehicle Class, Engine Size(L), Cylinders, Transmission, "
    "Fuel Type, Fuel Consumption City (L/100 km), Fuel Consumption Hwy (L/100 km),"
    "Fuel Consumption Comb (L/100 km), Fuel Consumption Comb (mpg)"
)
TARGET_COLUMN = "CO2 Emissions(g/km)"

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_PATH = os.path.join(DATA_DIR, "dataset.csv")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
STYLE_PATH = os.path.join(ASSETS_DIR, "style.css")


def ensure_directories() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)


ensure_directories()

