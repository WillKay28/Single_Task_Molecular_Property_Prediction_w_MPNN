from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data/raw/Acute_Toxicity_mouse_intraperitoneal_LD50.csv"
PROCESSED_DIR = ROOT / "data/processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
CHECKPOINT = ARTIFACT_DIR / "mpnn_best.pt"
METADATA = ARTIFACT_DIR / "model_metadata.json"

SEED = 42
TARGET_COL = "Toxicity Value"
SMILES_COL = "Canonical SMILES"
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
HIDDEN_DIM = 128
NUM_LAYERS = 3
DROPOUT = 0.15
PATIENCE = 15
