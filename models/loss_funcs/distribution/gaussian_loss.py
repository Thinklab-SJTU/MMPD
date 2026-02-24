import torch
import torch.nn as nn
import math
from einops import rearrange
from models.loss_funcs.base_loss import BaseLossFunc

class MLP(nn.Module):
    def __init__(self, d_model, n_layers):
        super(MLP, self).__init__()
        layers = []
        for _ in range(n_layers):
            layers.append(nn.Linear(d_model, d_model))
            layers.append(nn.SiLU())
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.mlp(x)

class Gaussian_MLP(nn.Module):
    def __init__(self, 
        d_condition,
        d_diffusion,  
        patch_size, 
        num_layers, 
    ):
        super(Gaussian_MLP, self).__init__()

        self.d_condition = d_condition
        self.d_diffusion = d_diffusion
        self.patch_size = patch_size
        self.num_layers = num_layers

        self.condition_embedder = nn.Linear(d_condition, d_diffusion)
        self.mlp = MLP(d_diffusion, num_layers)
        self.mu_head = nn.Linear(d_diffusion, patch_size)
        self.sigma_head = nn.Sequential(nn.Linear(d_diffusion, patch_size), nn.Softplus())


    def forward(self, condition):
        dec_condition = self.condition_embedder(condition) # [batch_size, data_dim, patch_num, d_diffusion]
        mlp_out = self.mlp(dec_condition)
        mu= self.mu_head(mlp_out)
        mu = rearrange(mu, 'b d n p -> b d (n p)')
        sigma=self.sigma_head(mlp_out)
        sigma = rearrange(sigma, 'b d n p -> b d (n p)')
        return mu, sigma

    
class Gaussian_loss(BaseLossFunc):
    def __init__(self, configs):
        super(Gaussian_loss, self).__init__()

        self.d_condition = configs.d_model
        self.d_diffusion = configs.d_diffusion
        self.patch_size = configs.patch_size
        self.diffusion_layers = configs.diffusion_layers
        self.out_len = configs.out_len

        self.net = Gaussian_MLP(d_condition=self.d_condition, d_diffusion=self.d_diffusion, patch_size=self.patch_size, num_layers=self.diffusion_layers)

    def compute_loss(self, target_seq, dec_condition, *args, **kwargs):
        batch_size, data_dim, seq_len = target_seq.shape
        _, _, patch_num, _ = dec_condition.shape

        assert patch_num == math.ceil(self.out_len / self.patch_size), f"Each token corresponds to a patch of length {self.patch_size}, so the number of patches should be ceil(out_len / patch_size)={math.ceil(self.out_len / self.patch_size)}, but got {patch_num}."
        point_to_pad = (self.patch_size - (seq_len % self.patch_size)) % self.patch_size
        if point_to_pad > 0:
            target_seq = torch.cat([target_seq, target_seq[:, :, -1:].expand(-1, -1, point_to_pad)], dim=-1)

        mu, sigma = self.net(dec_condition) #[batch_size, data_dim, seq_len]
        
        gaussian_distribution = torch.distributions.Normal(loc=mu, scale=sigma)
        negative_log_likelihood = -gaussian_distribution.log_prob(target_seq)
        loss = negative_log_likelihood.sum(dim=-1) 
        
        return loss

    @torch.no_grad()
    def predict(self, dec_condition, sample_num=1, *args, **kwargs):
        # dec_condition: [batch_size, patch_num, d_condition]
        mu, sigma = self.net(dec_condition)
        deterministic_pred = mu[:, :, :self.out_len]  # Use mu as deterministic predictions
        
        # Sample from the Gaussian distribution
        gaussian_distribution = torch.distributions.Normal(loc=mu, scale=sigma)
        samples = gaussian_distribution.sample((sample_num,)) # [sample_num, batch_size, data_dim, seq_len]
        prob_samples = samples.permute(1, 2, 0, 3)[:, :, :, :self.out_len]

        return deterministic_pred, None, prob_samples