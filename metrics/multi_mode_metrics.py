'''
Multi mode metrics for univariate time series forecasting
inputs:
    y_true: [batch_size, length]
    y_preds: [batch_size, mode_num, length]
'''

import torch
from einops import rearrange


def topK_metrics(y_true, multi_mode_preds, K=5, metric='mse'):
    '''
    y_true: [batch_size, length]
    multi_mode_preds: 
        mode_center: [batch_size, mode_num, length]
        mode_prob: [batch_size, mode_num]
    '''
    batch_size, length = y_true.shape

    pred_modes = multi_mode_preds['mode_center'] # [batch_size, mode_num, length]
    mode_num = pred_modes.shape[1]
    
    #select the top K modes
    mode_ranks = torch.argsort(multi_mode_preds['mode_prob'], descending=True, dim=1) # [batch_size, mode_num]
    topK_modes = pred_modes[torch.arange(batch_size)[:, None], mode_ranks[:, :K], :] # [batch_size, K, length]
    
    if metric == 'mse':
        modes_metrics = ((y_true[:, None, :] - topK_modes) ** 2).sum(dim=-1) # [batch_size, K]
    elif metric == 'mae':
        modes_metrics = torch.abs(y_true[:, None, :] - topK_modes).sum(dim=-1)
    else:
        raise ValueError(f"Unknown metric: {metric}")

    best_metric_in_K = modes_metrics.min(dim=1)[0] # [batch_size]

    return best_metric_in_K

def multi_mode_metrics(y_true, multi_mode_preds, K=3):
    '''
    y_true: [batch_size, length]
    y_pred_samples: [batch_size, sample_num, length]
    '''
    if len(y_true.shape) == 2:
        topK_mse = topK_metrics(y_true, multi_mode_preds, K=K, metric='mse')
        topK_mae = topK_metrics(y_true, multi_mode_preds, K=K, metric='mae')
    elif len(y_true.shape) == 3:
        batch_size, data_dim, length = y_true.shape
        flatten_y_true = rearrange(y_true, 'b d l -> (b d) l')
        flatten_mode_center = rearrange(multi_mode_preds['mode_center'], 'b d s l -> (b d) s l')
        flatten_mode_prob = rearrange(multi_mode_preds['mode_prob'], 'b d s-> (b d) s')
        topK_mse_flatten = topK_metrics(flatten_y_true, {'mode_center': flatten_mode_center, 'mode_prob': flatten_mode_prob}, K=K, metric='mse')
        topK_mae_flatten = topK_metrics(flatten_y_true, {'mode_center': flatten_mode_center, 'mode_prob': flatten_mode_prob}, K=K, metric='mae')
        topK_mse = rearrange(topK_mse_flatten, '(b d) -> b d', d=batch_size)
        topK_mae = rearrange(topK_mae_flatten, '(b d) -> b d', d=batch_size)

    return topK_mse, topK_mae