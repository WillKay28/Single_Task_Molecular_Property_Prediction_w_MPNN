import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool
from graph import ATOM_DIM, BOND_DIM

class MPNN(torch.nn.Module):
    def __init__(self, hidden_dim=128, num_layers=3, dropout=0.15):
        super().__init__()
        self.atom_encoder = nn.Linear(ATOM_DIM, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            self.convs.append(GINEConv(mlp, edge_dim=BOND_DIM))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, batch):
        x = self.atom_encoder(batch.x)
        for conv, norm in zip(self.convs, self.norms):
            updated = conv(x, batch.edge_index, batch.edge_attr)
            x = norm(x + self.dropout(torch.relu(updated)))
        pooled = torch.cat([global_mean_pool(x, batch.batch), global_max_pool(x, batch.batch)], dim=1)
        return self.head(pooled).view(-1)
