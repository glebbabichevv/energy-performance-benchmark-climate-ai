"""
LSTM model for climate forecasting.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')


class LSTMDataset(Dataset):
    """Dataset for LSTM training."""
    
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class LSTMModel(nn.Module):
    """LSTM model for time series forecasting."""
    
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


def create_sequences(data, targets, seq_length=30):
    """
    Create sequences for LSTM training.
    
    Parameters:
    -----------
    data : np.array
        Multivariate input data (N, num_features)
    targets : np.array
        Target values (N,)
    seq_length : int
        Sequence length
    """
    sequences = []
    target_sequences = []
    
    for i in range(len(data) - seq_length):
        sequences.append(data[i:i+seq_length])
        target_sequences.append(targets[i+seq_length])
    
    return np.array(sequences), np.array(target_sequences)


def predict(data, horizon=30, target_col='temperature', seq_length=30, epochs=20, 
            input_features=None):
    """
    Train LSTM model and make predictions (multivariate input, univariate output).
    
    Parameters:
    -----------
    data : pd.DataFrame
        Time series data with date, temperature, humidity, pressure
    horizon : int
        Number of days to forecast
    target_col : str
        Column name to forecast (default: 'temperature')
    seq_length : int
        Sequence length for LSTM (default: 30)
    epochs : int
        Number of training epochs (default: 20)
    input_features : list or None
        List of input feature columns. If None, uses ['temperature', 'humidity', 'pressure']
    
    Returns:
    --------
    tuple
        (predictions, loss_history)
    """
    # Default input features for multivariate forecasting
    if input_features is None:
        input_features = ['temperature', 'humidity', 'pressure']
    
    # Extract input features and target
    X_features = data[input_features].values  # (N, num_features)
    y_target = data[target_col].values  # (N,)
    
    # Normalize input features
    from sklearn.preprocessing import StandardScaler
    scaler_X = StandardScaler()
    X_normalized = scaler_X.fit_transform(X_features)
    
    # Normalize target
    scaler_y = StandardScaler()
    y_normalized = scaler_y.fit_transform(y_target.reshape(-1, 1)).flatten()
    
    # Create sequences
    X, y = create_sequences(X_normalized, y_normalized, seq_length)
    
    if len(X) == 0:
        # Not enough data, return simple forecast
        return np.full(horizon, y_target[-1]), {'train_loss': []}
    
    # Ensure minimum data for training
    if len(X) < seq_length + 10:
        # Very little data, return simple forecast
        return np.full(horizon, y_target[-1]), {'train_loss': []}
    
    # X shape is already (batch, seq_length, num_features)
    num_features = X.shape[2]
    
    # Split train/val - ensure minimum training samples
    min_train_samples = max(10, seq_length)
    if len(X) < min_train_samples:
        X_train, y_train = X, y
    else:
        split = max(min_train_samples, int(0.8 * len(X)))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]
    
    # Create datasets
    train_dataset = LSTMDataset(X_train, y_train)
    batch_size = min(32, len(X_train))  # Adjust batch size for small datasets
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model with correct input size
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMModel(input_size=num_features, hidden_size=64, num_layers=2).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Train model
    model.train()
    train_losses = []
    
    for epoch in range(epochs):
        epoch_losses = []
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs.squeeze(), batch_y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        
        avg_loss = np.mean(epoch_losses)
        train_losses.append(avg_loss)
    
    # Make predictions
    model.eval()
    predictions = []
    
    # Use last sequence as starting point
    last_sequence = X_normalized[-seq_length:].reshape(1, seq_length, num_features)
    last_sequence_tensor = torch.FloatTensor(last_sequence).to(device)
    
    with torch.no_grad():
        for _ in range(horizon):
            pred = model(last_sequence_tensor)
            # Ensure pred is scalar
            if pred.dim() > 1:
                pred_value = pred.cpu().numpy()[0, 0]
            else:
                pred_value = pred.cpu().numpy()[0]
            predictions.append(float(pred_value))
            
            # For multivariate input, we need to create next input
            # We predict temperature, but need all 3 features for next step
            # Use predicted temperature and last known humidity/pressure
            pred_normalized = float(pred_value)
            
            # Get last known values for humidity and pressure
            last_humidity = X_normalized[-1, 1]  # Assuming humidity is second feature
            last_pressure = X_normalized[-1, 2]  # Assuming pressure is third feature
            
            # Create next input vector (temperature, humidity, pressure)
            next_input = np.array([[pred_normalized, last_humidity, last_pressure]])
            next_input_tensor = torch.FloatTensor(next_input).reshape(1, 1, num_features).to(device)
            
            # Update sequence (sliding window)
            last_sequence_tensor = torch.cat([
                last_sequence_tensor[:, 1:, :],
                next_input_tensor
            ], dim=1)
    
    # Denormalize predictions
    predictions_normalized = np.array(predictions).reshape(-1, 1)
    predictions = scaler_y.inverse_transform(predictions_normalized).flatten()
    
    # Return predictions and loss history
    return predictions, {'train_loss': train_losses}

