import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import PROCESSED_DIR, REPORT_DIR, TARGET_COL


def main():
    path=PROCESSED_DIR/"cleaned_data.csv"
    if not path.exists():
        raise FileNotFoundError("Run python src/data.py first")
    df=pd.read_csv(path)
    out=REPORT_DIR/"figures"; out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,5)); ax.hist(df[TARGET_COL],bins=80); ax.set_xlabel("Toxicity Value (dataset units unspecified)"); ax.set_ylabel("Count"); ax.set_title("Raw target distribution"); fig.tight_layout(); fig.savefig(out/"target_distribution.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); ax.hist(np.log10(df[TARGET_COL]),bins=80); ax.set_xlabel("log10(Toxicity Value)"); ax.set_ylabel("Count"); ax.set_title("Log10 target distribution"); fig.tight_layout(); fig.savefig(out/"target_log10_distribution.png",dpi=160); plt.close(fig)
    print(f"Saved plots to {out}")

if __name__=="__main__": main()
