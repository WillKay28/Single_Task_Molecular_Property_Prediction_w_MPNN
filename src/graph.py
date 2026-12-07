import torch
from torch_geometric.data import Data
from rdkit import Chem

ATOM_NUMBERS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
HYBRIDIZATIONS = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
                  Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
                  Chem.rdchem.HybridizationType.SP3D2]


def one_hot(value, choices):
    return [float(value == x) for x in choices] + [float(value not in choices)]


def atom_features(atom):
    return (
        one_hot(atom.GetAtomicNum(), ATOM_NUMBERS)
        + one_hot(atom.GetTotalDegree(), list(range(6)))
        + one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
        + one_hot(int(atom.GetChiralTag()), [0, 1, 2, 3])
        + one_hot(atom.GetTotalNumHs(), list(range(5)))
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
        + one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
    )


def bond_features(bond):
    return (
        one_hot(bond.GetBondType(), [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
                                     Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC])
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
        + one_hot(int(bond.GetStereo()), list(range(6)))
    )

ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def smiles_to_graph(smiles, target=None):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edges, edge_attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = bond_features(bond)
        edges.extend([[i, j], [j, i]])
        edge_attrs.extend([feat, feat])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, BOND_DIM), dtype=torch.float)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if target is not None:
        data.y = torch.tensor([float(target)], dtype=torch.float)
    return data
