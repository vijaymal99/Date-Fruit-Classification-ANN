import torch
import torch.nn as nn
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel


# 1. Initialize FastAPI
app = FastAPI(title="Date Fruit Classification API")


# 2. Define ANN Architecture
class ANN(nn.Module):

    def __init__(self):
        super(ANN, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(34, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, 7)
        )

    def forward(self, x):
        return self.model(x)


# 3. Load trained model
model = ANN()

model.load_state_dict(
    torch.load("best_model.pt", map_location="cpu")
)

model.eval()


# 4. Load preprocessing files
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")


# 5. Input features
feature_names = [
    "AREA", "PERIMETER", "MAJOR_AXIS", "MINOR_AXIS",
    "ECCENTRICITY", "EQDIASQ", "SOLIDITY", "CONVEX_AREA",
    "EXTENT", "ASPECT_RATIO", "ROUNDNESS",
    "COMPACTNESS", "SHAPEFACTOR_1", "SHAPEFACTOR_2",
    "SHAPEFACTOR_3", "SHAPEFACTOR_4", "MeanRR",
    "MeanRG", "MeanRB", "StdDevRR", "StdDevRG",
    "StdDevRB", "SkewRR", "SkewRG", "SkewRB",
    "KurtosisRR", "KurtosisRG", "KurtosisRB",
    "EntropyRR", "EntropyRG", "EntropyRB",
    "ALLdaub4RR", "ALLdaub4RG", "ALLdaub4RB"
]


# 6. Define input format
class FruitData(BaseModel):
    features: list[float]


# 7. Home route
@app.get("/")
def home():

    return {
        "message": "Date Fruit Classification API is Running"
    }


# 8. Prediction route
@app.post("/predict")
def predict(data: FruitData):

    if len(data.features) != 34:
        return {
            "error": "Exactly 34 features are required"
        }

    input_df = pd.DataFrame(
        [data.features],
        columns=feature_names
    )

    scaled_data = scaler.transform(input_df)

    input_tensor = torch.tensor(
        scaled_data,
        dtype=torch.float32
    )

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        predicted_class = torch.argmax(
            probabilities, dim=1
        ).item()

    predicted_label = le.inverse_transform(
        [predicted_class]
    )[0]

    confidence = probabilities[0][predicted_class].item()

    return {
        "predicted_class": str(predicted_label),
        "confidence": float(round(confidence * 100, 2))
    }