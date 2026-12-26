import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import pandas as pd
import numpy as np
from migration_energy_nn import MigrationEnergyNN


# Train the model
def train_model(model, train_loader, criterion, optimizer, num_epochs=100):
    model.train()
    for epoch in range(num_epochs):
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()


# Validate the model
def validate_model(model, val_loader, criterion):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
    return val_loss / len(val_loader)


# Hyperparameter tuning function
def hyperparameter_tuning(features, targets, num_epochs=100):
    input_size = features.shape[1]
    output_size = 1

    hidden_sizes = [16, 32, 64]
    learning_rates = [0.001, 0.01, 0.1]
    batch_sizes = [16, 32, 64]

    kf = KFold(n_splits=5, shuffle=True, random_state=420)

    best_loss = float('inf')
    best_params = None

    for hidden_size in hidden_sizes:
        for lr in learning_rates:
            for batch_size in batch_sizes:
                fold_losses = []
                for train_idx, val_idx in kf.split(features):
                    scaler = StandardScaler()
                    train_features = torch.tensor(scaler.fit_transform(features[train_idx]), dtype=torch.float32)
                    val_features = torch.tensor(scaler.transform(features[val_idx]), dtype=torch.float32)
                    train_targets = torch.tensor(targets[train_idx], dtype=torch.float32).reshape(-1, 1)
                    val_targets = torch.tensor(targets[val_idx], dtype=torch.float32).reshape(-1, 1)

                    train_dataset = TensorDataset(train_features, train_targets)
                    val_dataset = TensorDataset(val_features, val_targets)

                    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

                    model = MigrationEnergyNN(input_size, hidden_size, output_size)
                    criterion = nn.MSELoss()
                    optimizer = optim.Adam(model.parameters(), lr=lr)

                    # Train and validate
                    train_model(model, train_loader, criterion, optimizer, num_epochs)
                    val_loss = validate_model(model, val_loader, criterion)

                    fold_losses.append(val_loss)

                avg_loss = np.mean(fold_losses)
                print(f"Hidden Size: {hidden_size}, Learning Rate: {lr}, Batch Size: {batch_size}, Average Loss: {avg_loss:.4f}")

                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_params = {'hidden_size': hidden_size, 'lr': lr, 'batch_size': batch_size}

    print(f"Best Params: {best_params}, Best Loss: {best_loss:.4f}")
    return best_params


if __name__ == "__main__":
    # Load data
    data = pd.read_excel("features.xlsx")
    features = data.iloc[:, 1:-1].values
    targets = data.iloc[:, -1].values

    torch.manual_seed(420)
    features, _, targets, _ = train_test_split(features, targets, test_size=0.2, random_state=12)

    # Perform hyperparameter tuning
    best_params = hyperparameter_tuning(features, targets)

    # Save best parameters
    joblib.dump(best_params, "best_params_VZr_VC.pkl")
    print("Hyperparameter tuning completed. Best parameters saved.")
