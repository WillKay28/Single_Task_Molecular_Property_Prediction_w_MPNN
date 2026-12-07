import json, sys, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import mlflow
import mlflow.pytorch
from torch.nn import SmoothL1Loss
from torch_geometric.loader import DataLoader
from config import *
from graph import smiles_to_graph
from model import MPNN
from metrics import regression_metrics

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROJECT_ROOT = Path(__file__).resolve().parents[1]

mlflow.set_tracking_uri(
    f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)

mlflow.set_experiment("Single-Task-Molecular-MPNN")

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_loader(path, shuffle=False):
    df = pd.read_csv(path)
    graphs = [smiles_to_graph(s, np.log10(float(y))) for s, y in zip(df[SMILES_COL], df[TARGET_COL])]
    return DataLoader(graphs, batch_size=BATCH_SIZE, shuffle=shuffle), df


def run_epoch(model, loader, optimizer, loss_fn, device, train=True):
    model.train(train); losses=[]
    for batch in loader:
        batch = batch.to(device)
        with torch.set_grad_enabled(train):
            pred = model(batch)
            loss = loss_fn(pred, batch.y.view(-1))
            if train:
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def predict(model, loader, device, mean, std):
    model.eval(); preds=[]; actual=[]
    with torch.no_grad():
        for batch in loader:
            batch=batch.to(device)
            p=model(batch).cpu().numpy()*std+mean
            preds.extend(p.tolist())
            actual.extend((batch.y.view(-1).cpu().numpy()*std+mean).tolist())
    return np.asarray(actual), np.asarray(preds)


def main():
    seed_everything()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True); REPORT_DIR.mkdir(parents=True, exist_ok=True)
    train_path=PROCESSED_DIR/"train.csv"; val_path=PROCESSED_DIR/"validation.csv"; test_path=PROCESSED_DIR/"test.csv"
    if not all(p.exists() for p in [train_path,val_path,test_path]):
        raise FileNotFoundError("Run `python src/data.py` first to create scaffold splits.")
    train_df=pd.read_csv(train_path)
    log_targets=np.log10(train_df[TARGET_COL].astype(float).values)
    y_mean=float(log_targets.mean()); y_std=float(log_targets.std())
    if not np.isfinite(y_std) or y_std == 0: raise ValueError("Training target standard deviation is zero/invalid")
    # Normalize labels in graph objects using training-only statistics.
    def loader(path, shuffle=False):
        df=pd.read_csv(path); graphs=[]
        for smi, target in zip(df[SMILES_COL], df[TARGET_COL]):
            y=(np.log10(float(target))-y_mean)/y_std
            graphs.append(smiles_to_graph(smi, y))
        return DataLoader(graphs,batch_size=BATCH_SIZE,shuffle=shuffle),df
    train_loader, _=loader(train_path,True); val_loader,_=loader(val_path); test_loader,test_df=loader(test_path)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=MPNN(HIDDEN_DIM,NUM_LAYERS,DROPOUT).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
    loss_fn=SmoothL1Loss()
    mlflow.set_experiment("Single-Task-Molecular-MPNN")
    best=float("inf"); best_epoch=0; wait=0
    with mlflow.start_run() as run:
        mlflow.log_params({"architecture":"GINE-MPNN","hidden_dim":HIDDEN_DIM,"num_layers":NUM_LAYERS,"dropout":DROPOUT,"batch_size":BATCH_SIZE,"learning_rate":LEARNING_RATE,"weight_decay":WEIGHT_DECAY,"epochs":EPOCHS,"target_transform":"log10_then_train_standardize","split":"Bemis-Murcko scaffold"})
        mlflow.log_param("device",str(device)); mlflow.log_param("train_rows",len(train_df))
        for epoch in range(1,EPOCHS+1):
            tr=run_epoch(model,train_loader,optimizer,loss_fn,device,True)
            va=run_epoch(model,val_loader,optimizer,loss_fn,device,False)
            mlflow.log_metrics({"train_loss":tr,"validation_loss":va},step=epoch)
            print(f"Epoch {epoch:03d} | train={tr:.5f} | val={va:.5f}")
            if va < best:
                best=va; best_epoch=epoch; wait=0
                torch.save({"model_state_dict":model.state_dict(),"model_config":{"hidden_dim":HIDDEN_DIM,"num_layers":NUM_LAYERS,"dropout":DROPOUT},"target_mean":y_mean,"target_std":y_std,"atom_dim":__import__('graph').ATOM_DIM,"bond_dim":__import__('graph').BOND_DIM},CHECKPOINT)
            else:
                wait+=1
                if wait>=PATIENCE:
                    print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}"); break
        checkpoint=torch.load(CHECKPOINT,map_location=device,weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        ylog_true,ylog_pred=predict(model,test_loader,device,y_mean,y_std)
        original_true=10**ylog_true; original_pred=10**ylog_pred
        log_metrics=regression_metrics(ylog_true,ylog_pred)
        original_metrics=regression_metrics(original_true,original_pred)
        print("Test metrics (log10 target):",log_metrics)
        print("Test metrics (original target scale):",original_metrics)
        mlflow.log_metrics({f"test_log_{k}":v for k,v in log_metrics.items()})
        mlflow.log_metrics({f"test_original_{k}":v for k,v in original_metrics.items()})
        mlflow.log_metric("best_epoch",best_epoch)
        output=test_df[[SMILES_COL,TARGET_COL]].copy(); output["predicted_toxicity_value"]=original_pred
        output.to_csv(REPORT_DIR/"test_predictions.csv",index=False)
        metadata={"run_id":run.info.run_id,"target_column":TARGET_COL,"target_transform":"log10","target_mean":y_mean,"target_std":y_std,"best_epoch":best_epoch,"test_log_metrics":log_metrics,"test_original_metrics":original_metrics,"device":str(device)}
        (ARTIFACT_DIR/"model_metadata.json").write_text(json.dumps(metadata,indent=2))
        mlflow.log_artifact(str(CHECKPOINT)); mlflow.log_artifact(str(ARTIFACT_DIR/"model_metadata.json")); mlflow.log_artifact(str(REPORT_DIR/"test_predictions.csv"))
    print(f"Saved model: {CHECKPOINT}")

if __name__=="__main__": main()
