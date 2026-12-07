import random
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split
from config import RAW_DATA, PROCESSED_DIR, SMILES_COL, TARGET_COL, SEED


def load_and_clean():
    if not RAW_DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_DATA}")
    df = pd.read_csv(RAW_DATA)
    required = [SMILES_COL, TARGET_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.copy()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df["mol"] = df[SMILES_COL].fillna("").map(Chem.MolFromSmiles)
    valid = df["mol"].notna() & df[TARGET_COL].notna() & (df[TARGET_COL] > 0)
    rejected = df.loc[~valid].drop(columns=["mol"])
    clean = df.loc[valid].copy()
    clean[SMILES_COL] = clean["mol"].map(Chem.MolToSmiles)
    def scaffold_id(mol):
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True)
        # Acyclic molecules have an empty Murcko scaffold; use their canonical
        # SMILES as a unique group instead of placing every acyclic molecule together.
        return scaffold if scaffold else "ACYCLIC:" + Chem.MolToSmiles(mol)
    clean["scaffold"] = clean["mol"].map(scaffold_id)
    clean = clean.drop(columns=["mol"])
    clean = clean.drop_duplicates(subset=[SMILES_COL]).reset_index(drop=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_DIR / "cleaned_data.csv", index=False)
    rejected.to_csv(PROCESSED_DIR / "rejected_rows.csv", index=False)
    print(f"Input rows: {len(df):,}")
    print(f"Valid rows after cleaning/deduplication: {len(clean):,}")
    print(f"Rejected rows: {len(rejected):,}")
    print(f"Unique scaffolds: {clean['scaffold'].nunique():,}")
    print("Target summary:")
    print(clean[TARGET_COL].describe())
    return clean


def scaffold_split(df, seed=SEED, fractions=(0.8, 0.1, 0.1)):
    """Group by Bemis-Murcko scaffold so a scaffold cannot cross splits."""
    rng = random.Random(seed)
    groups = {}
    for idx, scaffold in enumerate(df["scaffold"].fillna("")):
        groups.setdefault(scaffold, []).append(idx)
    scaffold_groups = list(groups.values())
    rng.shuffle(scaffold_groups)
    # Assign large scaffold groups first; deterministic tie/order after shuffle.
    scaffold_groups.sort(key=len, reverse=True)
    n = len(df)
    targets = [fractions[0] * n, (fractions[0] + fractions[1]) * n]
    buckets = [[], [], []]
    for group in scaffold_groups:
        # Put the next group in the split with the greatest remaining capacity.
        # Prefer train until it reaches its target, then validation, then test.
        if len(buckets[0]) < targets[0]:
            bucket = 0
        elif len(buckets[1]) + len(buckets[0]) < targets[1]:
            bucket = 1
        else:
            bucket = 2
        buckets[bucket].extend(group)
    # Very small datasets can yield an empty split; fail explicitly.
    if any(len(x) == 0 for x in buckets):
        raise ValueError("Scaffold split produced an empty partition; inspect scaffold distribution.")
    return [df.iloc[sorted(ix)].reset_index(drop=True) for ix in buckets]


def prepare_splits():
    df = load_and_clean()
    train, val, test = scaffold_split(df)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(part):,} rows; {part['scaffold'].nunique():,} scaffolds")
    sets = [set(x["scaffold"]) for x in (train, val, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "Scaffold leakage detected"
    print("Scaffold leakage check: PASS")
    return train, val, test

if __name__ == "__main__":
    prepare_splits()
