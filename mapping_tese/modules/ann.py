import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset


class SomatotopicANN(nn.Module):
    def __init__(self, input_size, dropout, hidden=(64, 16), n_classes=4):
        super().__init__()
        layers, prev = [], input_size
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_fold(X_tr, y_tr, X_val, y_val, hp, seed):
    """Fit scaler and ANN on the training runs; the checkpoint is chosen on the validation run only."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_t = torch.FloatTensor(scaler.transform(X_val))

    cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr_s), torch.LongTensor(y_tr)),
        batch_size=hp["batch_size"],
        shuffle=True,
    )

    torch.manual_seed(seed)
    model = SomatotopicANN(X_tr.shape[1], hp["dropout"], hp["hidden"])
    optimizer = optim.AdamW(model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(cw))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=hp["scheduler_patience"],
        min_lr=hp["learning_rate"] * 0.01,
    )

    best_bal, best_state, no_improve = -1.0, None, 0
    for epoch in range(hp["max_epochs"]):
        model.train()
        for bX, by in loader:
            optimizer.zero_grad()
            criterion(model(bX), by).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).argmax(dim=1).numpy()
        bal = balanced_accuracy_score(y_val, val_pred)
        scheduler.step(bal)

        if bal > best_bal:
            best_bal = bal
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= hp["patience"]:
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, epoch + 1

def _train(X_train, y_train, hp, seed, X_val=None, y_val=None, epochs=None):
    if not np.array_equal(np.unique(y_train), np.arange(4)):
        raise ValueError("The training split must contain all four classes.")
    if len(y_train) < 2:
        raise ValueError("Batch normalization requires at least two training samples.")

    torch.manual_seed(seed)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    batch_size = min(hp["batch_size"], len(y_train))
    if len(y_train) % batch_size == 1:
        batch_size = batch_size - 1 if batch_size > 2 else len(y_train)

    loader = DataLoader(
        TensorDataset(
            torch.FloatTensor(X_train_scaled),
            torch.LongTensor(y_train),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    class_weights = compute_class_weight(
        "balanced", classes=np.arange(4), y=y_train
    )
    model = SomatotopicANN(
        X_train.shape[1], hp["dropout"], hp["hidden"]
    )
    optimizer = optim.AdamW(
        model.parameters(),
        lr=hp["learning_rate"],
        weight_decay=hp["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights))

    if X_val is not None:
        X_val_tensor = torch.FloatTensor(scaler.transform(X_val))
        max_epochs = hp["max_epochs"]
        best_score = -1.0
        best_epoch = 0
        no_improvement = 0
    else:
        if epochs is None or epochs < 1:
            raise ValueError("A positive epoch count is required for refitting.")
        max_epochs = epochs

    for epoch in range(max_epochs):
        model.train()
        for batch_features, batch_labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()

        if X_val is not None:
            model.eval()
            with torch.no_grad():
                predictions = model(X_val_tensor).argmax(dim=1).numpy()
            score = balanced_accuracy_score(y_val, predictions)

            if score > best_score:
                best_score = score
                best_epoch = epoch + 1
                no_improvement = 0
            else:
                no_improvement += 1

            if no_improvement >= hp["patience"]:
                break

    model.eval()
    return model, scaler, best_epoch if X_val is not None else max_epochs


def train_fold_fixed_lr(X_tr, y_tr, X_val, y_val, hp, seed):
    return _train(X_tr, y_tr, hp, seed, X_val=X_val, y_val=y_val)

def train_fixed_epochs(X_train, y_train, hp, seed, epochs):
    return _train(X_train, y_train, hp, seed, epochs=epochs)

def predict(model, scaler, X):
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(scaler.transform(X))).argmax(dim=1).numpy()


def train_run_fold(X, y, groups, test_run, hp, seed, strategy):
    runs = np.unique(groups)
    if test_run not in runs:
        raise ValueError(f"Test run {test_run} is not present.")

    training_runs = runs[runs != test_run]
    if strategy == "single_validation":
        if len(training_runs) < 2:
            raise ValueError("Single validation requires at least three runs.")

        test_position = np.flatnonzero(runs == test_run)[0]
        val_run = runs[(test_position + 1) % len(runs)]
        train_idx = (groups != test_run) & (groups != val_run)
        val_idx = groups == val_run

        model, scaler, epochs_run = train_fold(
            X[train_idx], y[train_idx],
            X[val_idx], y[val_idx],
            hp, seed,
        )
        return model, scaler, {
            "validation_run": int(val_run),
            "epochs_run": epochs_run,
        }

    if strategy == "nested_refit":
        if len(training_runs) < 3:
            raise ValueError("Nested refit requires at least four runs.")

        best_epochs = []
        for val_run in training_runs:
            train_idx = (groups != test_run) & (groups != val_run)
            val_idx = groups == val_run

            _, _, best_epoch = train_fold_fixed_lr(
                X[train_idx], y[train_idx],
                X[val_idx], y[val_idx],
                hp, seed,
            )
            best_epochs.append(best_epoch)

        refit_epochs = int(np.median(best_epochs))
        refit_idx = groups != test_run
        model, scaler, _ = train_fixed_epochs(
            X[refit_idx], y[refit_idx], hp, seed, refit_epochs
        )
        return model, scaler, {
            "inner_best_epochs": best_epochs,
            "refit_epochs": refit_epochs,
        }

    raise ValueError(f"Unknown training strategy: {strategy!r}")