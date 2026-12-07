import sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from metrics import regression_metrics
from config import PROCESSED_DIR, SMILES_COL, TARGET_COL, REPORT_DIR


def fingerprints(smiles, radius=2, n_bits=2048):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out=[]
    for s in smiles:
        mol=Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {s}")
        fp = generator.GetFingerprint(mol)
        arr=np.zeros((n_bits,),dtype=np.uint8); DataStructs.ConvertToNumpyArray(fp,arr); out.append(arr)
    return np.asarray(out)

def main():
    train=pd.read_csv(PROCESSED_DIR/"train.csv"); val=pd.read_csv(PROCESSED_DIR/"validation.csv"); test=pd.read_csv(PROCESSED_DIR/"test.csv")
    Xtr=fingerprints(train[SMILES_COL]); Xv=fingerprints(val[SMILES_COL]); Xte=fingerprints(test[SMILES_COL])
    ytr=np.log10(train[TARGET_COL].values); yv=np.log10(val[TARGET_COL].values); yte=np.log10(test[TARGET_COL].values)
    model=RandomForestRegressor(n_estimators=500,min_samples_leaf=2,max_features="sqrt",n_jobs=-1,random_state=42)
    model.fit(Xtr,ytr)
    pred_log=model.predict(Xte); pred=10**pred_log; true=test[TARGET_COL].values
    print("Random Forest baseline (log10):",regression_metrics(yte,pred_log))
    print("Random Forest baseline (original):",regression_metrics(true,pred))
    REPORT_DIR.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"smiles":test[SMILES_COL],"actual":true,"predicted":pred}).to_csv(REPORT_DIR/"baseline_test_predictions.csv",index=False)

if __name__=="__main__": main()
