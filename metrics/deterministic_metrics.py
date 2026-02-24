'''
Deterministic metrics for univariate time series forecasting
inputs:
    y_true: [batch_size, length]
    y_pred: [batch_size, length]
'''

import torch

def mse_loss(y_true, y_pred):
    return (y_true - y_pred) ** 2 # [batch_size, length]

def mae_loss(y_true, y_pred):
    return torch.abs(y_true - y_pred) # [batch_size, length]


def deterministic_metrics(y_true, y_pred):
    mse = mse_loss(y_true, y_pred)
    mae = mae_loss(y_true, y_pred)

    return mse, mae