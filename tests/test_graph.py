import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from graph import smiles_to_graph, ATOM_DIM, BOND_DIM

def test_ethanol_graph():
    g=smiles_to_graph("CCO",1.0)
    assert g.x.shape[0]==3
    assert g.x.shape[1]==ATOM_DIM
    assert g.edge_index.shape==(2,4)
    assert g.edge_attr.shape==(4,BOND_DIM)
    assert float(g.y.item())==1.0

def test_single_atom_graph():
    g=smiles_to_graph("[Na+]")
    assert g.x.shape[0]==1
    assert g.edge_index.shape==(2,0)
