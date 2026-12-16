import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset


class SomatotopicCNN(nn.Module):
    def __init__(self, channels_1=32, channels_2=16, dropout=0.4):
        super().__init__()
        self.conv1 = nn.Conv3d(2, channels_1, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(channels_1)
        self.pool1 = nn.MaxPool3d(2)

        self.conv2 = nn.Conv3d(
            channels_1, channels_2, kernel_size=3, padding=1, stride=2
        )
        self.bn2 = nn.BatchNorm3d(channels_2)
        self.pool2 = nn.AdaptiveAvgPool3d(1)

        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(channels_2, 4)

    def forward(self, features):
        features = self.pool1(F.relu(self.bn1(self.conv1(features))))
        features = F.relu(self.bn2(self.conv2(features)))
        features = self.pool2(features).flatten(1)
        return self.output(self.dropout(features))


def voxel_features_to_3d(features, masker):
    mask = masker.mask_img_.get_fdata().astype(bool)
    coordinates = np.argwhere(mask)

    if features.ndim != 2 or features.shape[1] != len(coordinates):
        raise ValueError(
            f"Feature shape {features.shape} does not match "
            f"the mask's {len(coordinates)} voxels."
        )

    lower = coordinates.min(axis=0)
    upper = coordinates.max(axis=0) + 1
    shape = tuple(upper - lower)
    relative = coordinates - lower

    volumes = np.zeros((len(features), 2, *shape), dtype=np.float32)
    volumes[:, 0, relative[:, 0], relative[:, 1], relative[:, 2]] = features
    volumes[:, 1, relative[:, 0], relative[:, 1], relative[:, 2]] = 1.0
    return volumes


def train_fold(X_train, y_train, X_val, y_val, masker, hp, seed, device):
    if not np.array_equal(np.unique(y_train), np.arange(4)):
        raise ValueError("The training split must contain all four classes.")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    train_volumes = torch.from_numpy(voxel_features_to_3d(X_train_scaled, masker))
    val_volumes = torch.from_numpy(voxel_features_to_3d(X_val_scaled, masker)).to(device)
    train_labels = torch.as_tensor(y_train, dtype=torch.long)

    loader = DataLoader(
        TensorDataset(train_volumes, train_labels),
        batch_size=hp["batch_size"],
        shuffle=True,
    )

    class_weights = compute_class_weight(
        "balanced", classes=np.arange(4), y=y_train
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )

    model = SomatotopicCNN(
        hp["channels_1"], hp["channels_2"], hp["dropout"]
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=hp["scheduler_patience"],
        min_lr=hp["min_learning_rate"],
    )

    best_score = -np.inf
    best_state = None
    best_epoch = 0
    no_improvement = 0

    for epoch in range(hp["max_epochs"]):
        model.train()
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            loss = criterion(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            predictions = model(val_volumes).argmax(dim=1).cpu().numpy()

        score = balanced_accuracy_score(y_val, predictions)
        scheduler.step(score)

        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1

        if no_improvement >= hp["patience"]:
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, best_epoch


def predict(model, scaler, X, masker, device, batch_size=4):
    scaled = scaler.transform(X)
    volumes = torch.from_numpy(voxel_features_to_3d(scaled, masker))
    loader = DataLoader(volumes, batch_size=batch_size, shuffle=False)

    predictions = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            predictions.append(model(batch.to(device)).argmax(dim=1).cpu())

    return torch.cat(predictions).numpy()