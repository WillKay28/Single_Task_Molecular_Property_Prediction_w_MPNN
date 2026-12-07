# Single_Task_Molecular_Property_Prediction_w_MPNN

This project covers the ML lifecycle for a model that learns from your supplied toxicity dataset and predicts acute toxicity for a new molecule submitted as a SMILES string.

The project will cover the complete ML lifecycle:
1. Dataset exploration and validation.
2. Molecular structure standardization.
3. SMILES-to-molecular-graph conversion.
4. Random Forest baseline.
5. MPNN architecture development.
6. Model training using PyTorch Geometric.
7. Model evaluation.
8. MLflow experiment tracking.
9. Model inference using a new SMILES string.
10. FastAPI deployment.
11. Streamlit scientist-facing interface.
12. Docker containerization.

## Data
We will use the data Acute_Toxicity_mouse_intraperitoneal_LD50.csv from the Toxicology dataset repository.
The important columns are:
- Canonical SMILES: molecular structure.
- Toxicity Value: target variable.

The toxicity values span several orders of magnitude.
Training directly on these values could cause the model to focus excessively on large observations.

Instead, we will train using log-transformed toxicity values. 
When making predictions, we will apply the inverse log transformation to convert the predicted values back to their original scale.

### Project structure
```sh
mkdir -p data/raw
mkdir -p data/processed
mkdir -p notebooks
mkdir -p src/data
mkdir -p src/features
mkdir -p src/models
mkdir -p src/evaluation
mkdir -p src/inference
mkdir -p api
mkdir -p frontend
mkdir -p artifacts
mkdir -p reports/figures
mkdir -p tests
```

### Create a Conda Environment
```sh
conda create -n molecule-mpnn python=3.12 -y
conda activate molecule-mpnn
conda install -c conda-forge rdkit -y
```

### Install dependencies
```sh
cat > requirements.txt <<'EOF'
numpy
pandas
scikit-learn
matplotlib
seaborn
torch-geometric
mlflow
fastapi
uvicorn[standard]
pydantic
streamlit
requests
joblib
EOF
```

```sh
pip install -r requirements.txt
python -m pip install fastapi "uvicorn[standard]" pydantic
```

### Install CUDA-enabled PyTorch & Verify
For my RTX 4070 SUPER:
```sh
pip install torch --index-url https://download.pytorch.org/whl/cu130

python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

### Save the environment dependencies
```sh
pip freeze > requirements-lock.txt
conda env export --no-builds > environment.yml
```

You now have:
- requirements.txt        — project dependencies.
- requirements-lock.txt   — installed Python package versions.
- environment.yml         — Conda environment configuration.

## Prepare the data

### Load, Clean, Scaffold & Prepare Split
This script validates required columns, parses SMILES with RDKit, remove invalid rows and non-positive/missing targets, canonical SMILES, removes duplicate canonical structures, calculates Bemis-Murcko scaffolds, and creates scaffold-disjoint train/validation/test CSVs.
```sh
python src/data.py
```

### Generate exploratory data analysis plots (to see why we may need log transforms)
```sh
python src/eda.py
```

## Train a Baseline Random Forest Model
This trains a Random Forest model on 2048-bit Morgan fingerprints, using the same scaffold split and log10 target transform.
This gives us a baseline against which to compare to MPNN
```sh
python src/baseline.py
```

Now, we know why we need the log transforms sometimes.
Results: 

```sh
Random Forest baseline (log10): {'mae': 0.42635402688352275, 'rmse': 0.6066145051517842, 'r2': 0.3444148589135697}
Random Forest baseline (original): {'mae': 466.1258962795941, 'rmse': 1489.7860886422477, 'r2': -0.0020062413087453823}
```

## Train the MPNN Model
The MPNN uses atom/bond features, edge-aware node features (GINE message passing), residual connections, LayerNorm, mean/max graph pooling, SmoothL1Loss, AdamW optimizer, gradient clipping, early stopping, and test-set evaluation. 
The target is transformed with log10 and standardized using training-set statistics only. 

We will save the best model checkpoint to artifacts/mpnn_best.pt; test predictions and metrics are saved under reports/ and model metadata under artifacts/.

```sh
python src/train.py
```

## View MLflow Experiments
```sh
mlflow ui \
  --backend-store-uri "sqlite:///$(pwd)/mlflow.db" \
  --host 127.0.0.1 \
  --port 5000
```
Open http://localhost:5000 in your browser to view the MLflow experiments.


## Run the API
"python -m" just makes sure that the uvicorn command is run in the Conda environment where the model was trained.

```sh
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
On your browser, go to http:localhost:8000/docs

In your terminal, run an inference:
```sh
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"smiles":"CCO"}'
```

## Launch Streamlit Frontend
While running FastAPI, run the command:
```sh
streamlit run frontend/app.py
```

On your browser, go to http://localhost:8501


### Examine the Molecular graph representation
Before training anything, we must understand what RDKit does to represent a molecule with a graph
Consider ethanol:
    CCO

It has 3 atoms: Carbon, Carbon, Oxygen
And 2 chemical bonds.

Our graph generator creates 3 important tensors:
```sh
1. x:          Numerical representation of atoms
2. edge_index: Describes which atoms are connected
3. edge_attr:  Numerical representation of chemical bonds
```

For this implementation:
- Each atom has 133 features.
- Each bond has 14 features.
- Each chemical bond is represented in both directions.
For ethanol, the shapes should be:

x          = [3, 133]
edge_index = [2, 4]
edge_attr  = [4, 14]

This is the input that our neural network will receive and understand as a graph and not an ordinary numerical feature vector. 


