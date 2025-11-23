"""
N-BEATS model for climate forecasting.
Simplified implementation for benchmarking.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')


class NBeatsBlock(nn.Module):
    """Single N-BEATS block."""
    
    def __init__(self, input_size, theta_size, basis_function):
        super(NBeatsBlock, self).__init__()
        self.input_size = input_size
        self.theta_size = theta_size
        self.basis_function = basis_function
        
        # Fully connected layers
        self.layers = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, theta_size)
        )
    
    def forward(self, x):
        return self.layers(x)


class NBeatsModel(nn.Module):
    """Simplified N-BEATS model with multivariate input support."""
    
    def __init__(self, input_size=30, forecast_length=30, num_blocks=3, num_features=1):
        super(NBeatsModel, self).__init__()
        self.input_size = input_size
        self.forecast_length = forecast_length
        self.num_blocks = num_blocks
        self.num_features = num_features
        
        # Trend basis
        self.trend_blocks = nn.ModuleList([
            NBeatsBlock(input_size, forecast_length + 4, 'trend')
            for _ in range(num_blocks)
        ])
        
        # Seasonality basis
        self.seasonality_blocks = nn.ModuleList([
            NBeatsBlock(input_size, forecast_length + 4, 'seasonality')
            for _ in range(num_blocks)
        ])
        
        # Backcast and forecast layers
        self.trend_forecast = nn.Linear(forecast_length + 4, forecast_length)
        self.seasonality_forecast = nn.Linear(forecast_length + 4, forecast_length)
    
    def forward(self, x):
        trend_forecast = torch.zeros(x.size(0), self.forecast_length, device=x.device)
        seasonality_forecast = torch.zeros(x.size(0), self.forecast_length, device=x.device)
        
        residual = x
        
        for i in range(self.num_blocks):
            # Trend block
            trend_theta = self.trend_blocks[i](residual)
            trend_f = self.trend_forecast(trend_theta)
            trend_forecast = trend_forecast + trend_f
            
            # Seasonality block
            seasonality_theta = self.seasonality_blocks[i](residual)
            seasonality_f = self.seasonality_forecast(seasonality_theta)
            seasonality_forecast = seasonality_forecast + seasonality_f
            
            # Update residual (simplified)
            residual = residual - (trend_f.mean(dim=1, keepdim=True) + 
                                  seasonality_f.mean(dim=1, keepdim=True))
        
        return trend_forecast + seasonality_forecast


def create_sequences(data, targets, seq_length=30, forecast_length=30):
    """
    Create sequences for N-BEATS training.
    
    Parameters:
    -----------
    data : np.array
        Multivariate input data (N, num_features)
    targets : np.array
        Target values (N,)
    seq_length : int
        Sequence length
    forecast_length : int
        Forecast horizon
    """
    sequences = []
    target_sequences = []
    
    for i in range(len(data) - seq_length - forecast_length + 1):
        sequences.append(data[i:i+seq_length])
        target_sequences.append(targets[i+seq_length:i+seq_length+forecast_length])
    
    return np.array(sequences), np.array(target_sequences)


def predict(data, horizon=30, target_col='temperature', seq_length=30, epochs=15,
            input_features=None):
    """
    Train N-BEATS model and make predictions (multivariate input, univariate output).
    
    Parameters:
    -----------
    data : pd.DataFrame
        Time series data with date, temperature, humidity, pressure
    horizon : int
        Number of days to forecast
    target_col : str
        Column name to forecast (default: 'temperature')
    seq_length : int
        Sequence length for input (default: 30)
    epochs : int
        Number of training epochs (default: 15)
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
    X, y = create_sequences(X_normalized, y_normalized, seq_length, horizon)
    
    if len(X) == 0:
        # Not enough data, return simple forecast
        return np.full(horizon, y_target[-1]), {'train_loss': []}
    
    # X shape is (batch, seq_length, num_features)
    num_features = X.shape[2]
    
    # Split train/val
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    # Flatten features for N-BEATS (it expects flattened input)
    X_train_flat = X_train.reshape(X_train.shape[0], -1)  # (batch, seq_length * num_features)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    
    # Create datasets
    train_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train_flat),
        torch.FloatTensor(y_train)
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # Initialize model with flattened input size
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = NBeatsModel(
        input_size=seq_length * num_features, 
        forecast_length=horizon,
        num_features=num_features
    ).to(device)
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
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        
        avg_loss = np.mean(epoch_losses)
        train_losses.append(avg_loss)
    
    # Make predictions
    model.eval()
    last_sequence = X_normalized[-seq_length:].reshape(1, -1)  # Flatten
    last_sequence_tensor = torch.FloatTensor(last_sequence).to(device)
    
    with torch.no_grad():
        predictions_normalized = model(last_sequence_tensor).cpu().numpy()[0]
    
    # Denormalize
    predictions = scaler_y.inverse_transform(predictions_normalized.reshape(-1, 1)).flatten()
    
    # Return predictions and loss history
    return predictions, {'train_loss': train_losses}

