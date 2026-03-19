from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle

app = FastAPI(title="API Titanic", version="1.0")

# Cargar modelo y columnas
with open("modelo_titanic.pkl", "rb") as f:
    modelo = pickle.load(f)

with open("columnas.pkl", "rb") as f:
    columnas_modelo = pickle.load(f)


class PassengerInput(BaseModel):
    Pclass: int
    Age2: int   # 1 = mayor de 18, 2 = menor o igual a 18
    Sex2: int   # 1 = female, 2 = male


@app.get("/")
def home():
    return {"mensaje": "API Titanic activa"}


@app.post("/predict")
def predict(data: PassengerInput):
    nuevo_pasajero = pd.DataFrame([{
        "Pclass": data.Pclass,
        "Age2": data.Age2,
        "Sex2": data.Sex2
    }])

    # Reordenar columnas exactamente como en el entrenamiento
    nuevo_pasajero = nuevo_pasajero[columnas_modelo]

    prediccion = modelo.predict(nuevo_pasajero)[0]

    resultado = "Sobrevive" if prediccion == 1 else "No sobrevive"

    return {
        "prediccion": int(prediccion),
        "resultado": resultado,
        "datos_enviados": data.dict()
    }
