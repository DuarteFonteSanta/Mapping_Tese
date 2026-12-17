"""GCN/GAT somatotopic graph models and single-fold training on the voxel graph."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, global_max_pool, global_mean_pool
from .graphs import build_6nn_edge_index, make_graph_dataset
from .training import class_weights_tensor, evaluate_model

N_CLASSES = 4

import warnings
warnings.filterwarnings("ignore", message=".*torch-scatter.*")


class SomatotopicGCN(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=64, n_classes=N_CLASSES, dropout=0.25):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.res_proj = nn.Linear(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, n_classes)
        self.dropout = dropout

    def forward(self, x, edge_index, batch):
        x = F.elu(self.bn1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        residual = self.res_proj(x)
        x = F.elu(self.bn2(self.conv2(x, edge_index))) + residual
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(global_mean_pool(x, batch))


class SomatotopicGAT(nn.Module):
    def __init__(self, hidden=64, heads=4, num_classes=N_CLASSES, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATConv(1, hidden, heads=heads, concat=True, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(hidden * heads)
        self.conv2 = GATConv(hidden * heads, hidden, heads=1, concat=False, dropout=dropout)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.skip = nn.Linear(hidden * heads, hidden)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x, edge_index, batch):
        x = F.elu(self.bn1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        residual = self.skip(x)
        x = F.elu(self.bn2(self.conv2(x, edge_index)) + residual)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(global_max_pool(x, batch))


GNN_MODELS = {"gcn": SomatotopicGCN, "gat": SomatotopicGAT}


def build_gnn(name, hp):
    if name == "gcn":
        return SomatotopicGCN(1, hp["hidden"], N_CLASSES, hp["dropout"])
    if name == "gat":
        return SomatotopicGAT(hp["hidden"], hp["heads"], N_CLASSES, hp["dropout"])
    raise ValueError(f"Unknown GNN model {name!r}; choose from {sorted(GNN_MODELS)}")


def edge_index_from_masker(masker):
    voxel_coords = np.argwhere(masker.mask_img_.get_fdata().astype(bool))
    return build_6nn_edge_index(voxel_coords)


def train_fold(model_name, X_train, y_train, X_val, y_val, edge_index, hp, seed, device):
    if not np.array_equal(np.unique(y_train), np.arange(N_CLASSES)):
        raise ValueError("The training split must contain all four classes.")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    train_loader = DataLoader(
        make_graph_dataset(X_train_scaled, y_train, edge_index),
        batch_size=hp["batch_size"], shuffle=True,
    )
    val_loader = DataLoader(
        make_graph_dataset(X_val_scaled, y_val, edge_index),
        batch_size=hp["batch_size"], shuffle=False,
    )

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = build_gnn(model_name, hp).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor(y_train, N_CLASSES, device))
    optimizer = AdamW(model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=hp["scheduler_patience"])

    best_score, best_state, best_epoch, no_improvement = -np.inf, None, 0, 0
    for epoch in range(1, hp["max_epochs"] + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch.x, batch.edge_index, batch.batch), batch.y)
            loss.backward()
            optimizer.step()

        _, score, _, _ = evaluate_model(model, val_loader, device)
        scheduler.step(score)

        if score > best_score:
            best_score, best_epoch, no_improvement = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_improvement += 1
        if no_improvement >= hp["patience"]:
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, best_epoch


@torch.no_grad()
def predict(model, scaler, X, edge_index, batch_size, device):
    placeholder_labels = np.zeros(len(X), dtype=np.int64)
    loader = DataLoader(
        make_graph_dataset(scaler.transform(X), placeholder_labels, edge_index),
        batch_size=batch_size, shuffle=False,
    )
    model.eval()
    predictions = []
    for batch in loader:
        batch = batch.to(device)
        predictions.append(model(batch.x, batch.edge_index, batch.batch).argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)