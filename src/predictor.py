import json
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from torch_geometric.data import Batch
from config import CHECKPOINT, ARTIFACT_DIR
from graph import smiles_to_graph
from model import MPNN

class MolecularPredictor:
    def __init__(self, checkpoint_path=CHECKPOINT):
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt=torch.load(checkpoint_path,map_location=self.device,weights_only=False)
        self.model=MPNN(**ckpt["model_config"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"]); self.model.eval()
        self.mean=ckpt["target_mean"]; self.std=ckpt["target_std"]
        self.train_fps=[]
        train_csv=Path(__file__).resolve().parents[1]/"data/processed/train.csv"
        if train_csv.exists():
            import pandas as pd
            for s in pd.read_csv(train_csv)["Canonical SMILES"]:
                m=Chem.MolFromSmiles(s)
                self.train_fps.append(AllChem.GetMorganFingerprintAsBitVect(m,2,nBits=2048))

    def predict(self, smiles):
        mol=Chem.MolFromSmiles(smiles)
        if mol is None: raise ValueError("Invalid SMILES string")
        canonical=Chem.MolToSmiles(mol)
        graph=smiles_to_graph(canonical)
        batch=Batch.from_data_list([graph]).to(self.device)
        with torch.no_grad():
            normalized=float(self.model(batch).item())
        log_value=normalized*self.std+self.mean
        value=float(10**log_value)
        similarity=None
        if self.train_fps:
            fp=AllChem.GetMorganFingerprintAsBitVect(mol,2,nBits=2048)
            similarity=float(max(DataStructs.BulkTanimotoSimilarity(fp,self.train_fps)))
        return {"canonical_smiles":canonical,"predicted_toxicity_value":value,"predicted_log10_value":float(log_value),"max_training_tanimoto_similarity":similarity}
