import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rdkit import Chem
from predictor import MolecularPredictor

app=FastAPI(title="Molecular Property Prediction API",version="1.0.0")
predictor=None

class PredictionRequest(BaseModel):
    smiles: str = Field(...,min_length=1,description="A valid molecular SMILES string")

@app.on_event("startup")
def load_model():
    global predictor
    predictor=MolecularPredictor()

@app.get("/health")
def health():
    return {"status":"ok","model_loaded":predictor is not None}

@app.post("/predict")
def predict(request:PredictionRequest):
    if Chem.MolFromSmiles(request.smiles) is None:
        raise HTTPException(status_code=422,detail="Invalid SMILES string")
    try:
        return predictor.predict(request.smiles)
    except Exception as exc:
        raise HTTPException(status_code=500,detail=str(exc))
