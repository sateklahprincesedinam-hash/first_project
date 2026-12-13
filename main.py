
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


pipe = joblib.load("my_route.joblib")


class RouteInput(BaseModel):
    hour: float
    day_of_week: int
    is_weekend: int
    rain: int


@app.post("/predict")
def predict(data: RouteInput):
    row = pd.DataFrame([data.model_dump()])
    route = pipe.predict(row)[0]
    return {"fastest_route": str(route)}
