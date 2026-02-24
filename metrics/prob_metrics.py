'''
Probabilistic metrics for univariate time series forecasting
inputs:
    y_true: [batch_size, length]
    y_preds: [batch_size, sample_num, length]
'''

import torch
from einops import rearrange
import numpy as np

############################################################################################################
'''
CRPS
crps_cdf: by empirical CD: FRPS(F, y) = int (F(x) - 1_{x>=y})^2 dx
crps_GR: Gneiting and Raftery (2007): CRPS(F, y) = E_F|X - y| - 1/2 * E_F|X - X'|
'''

def crps_cdf(y_true, y_preds):
    '''
    CRPS(F, y) = int (F(x) - 1_{x>=y})^2 dx
    '''

    batch_size, sample_num, length = y_preds.shape

    y_x_combined = torch.cat([y_true[:, None, :], y_preds], dim=1) # [batch_size, sample_num+1, length]
    y_x_sorted, _ = torch.sort(y_x_combined, dim=1, stable=True) # [batch_size, sample_num+1, length]

    forecast_cdf_counts = torch.arange(1, sample_num+2)[None, :, None].repeat(batch_size, 1, length).float().to(y_preds.device)
    forecast_cdf_counts[y_x_sorted >= y_true[:, None, :]] -= 1 # [batch_size, sample_num+1, length]
    forecast_cdf = 1.0 * forecast_cdf_counts / sample_num #forecast_cdf[i] = F(y), y in [y_i, y_{i+1})

    indactor_cdf = (y_x_sorted >= y_true[:, None, :]).float()

    integral = (((forecast_cdf - indactor_cdf)**2)[:, :-1, :] * (y_x_sorted[:, 1:, :] - y_x_sorted[:, :-1, :])).sum(dim=1)
    
    return integral # [batch_size, length]

def crps_GR(y_true, y_preds):
    '''
    CRPS(F, y) = E_F|X - y| - 1/2 * E_F|X - X'|
    '''
    
    batch_size, sample_num, length = y_preds.shape

    if batch_size < 100:
        expected_abs = torch.abs(y_preds - y_true[:, None, :]).mean(dim=1)
        expected_cross = torch.abs(y_preds[:, :, None, :] - y_preds[:, None, :, :]).mean(dim=(1, 2)) 
    else:
        expected_abs = torch.zeros(batch_size, length).to(y_preds.device)
        expected_cross = torch.zeros(batch_size, length).to(y_preds.device)
        i = 0
        while 100*i < batch_size:
            end = min(100*(i+1), batch_size)
            expected_abs[100*i:end] = torch.abs(y_preds[100*i:end] - y_true[100*i:end][:, None, :]).mean(dim=1)
            expected_cross[100*i:end] = torch.abs(y_preds[100*i:end][:, :, None, :] - y_preds[100*i:end][:, None, :, :]).mean(dim=(1, 2))
            # expected_abs[i] = torch.abs(y_preds[i] - y_true[i][None, :]).mean(dim=0)
            # expected_cross[i] = torch.abs(y_preds[i][:, None, :] - y_preds[i][None, :, :]).mean(dim=(0, 1))
            i += 1
        

    crps = expected_abs - 0.5 * expected_cross
    
    return crps # [batch_size, length]


def probabilistic_metrics(y_true, y_pred_samples):
    '''
    y_true: [batch_size, length]
    y_pred_samples: [batch_size, sample_num, length]
    '''
    if len(y_true.shape) == 2:
        crps = crps_GR(y_true, y_pred_samples)
    elif len(y_true.shape) == 3:
        batch_size, data_dim, length = y_true.shape
        flatten_y_true = rearrange(y_true, 'b d l -> (b d) l')
        flatten_y_pred_samples = rearrange(y_pred_samples, 'b d s l -> (b d) s l')
        crps_flatten = crps_GR(flatten_y_true, flatten_y_pred_samples) # [batch_size*data_dim, length]

        crps = rearrange(crps_flatten, '(b d) l -> b d l', d=data_dim)

    return crps