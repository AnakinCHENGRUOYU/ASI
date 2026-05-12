import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def softplus(x):
    return torch.log1p(torch.exp(x))


class GaussianSampler:

    @staticmethod
    def sample(mu, rho):
        sigma = softplus(rho)
        eps = torch.randn_like(mu)
        return mu + sigma * eps, sigma


class ScaleMixturePrior:

    def __init__(self, pi, sigma1, sigma2):
        self.pi = pi
        self.sigma1 = sigma1
        self.sigma2 = sigma2

    def log_prob(self, w):

        normal1 = torch.distributions.Normal(0, self.sigma1)
        normal2 = torch.distributions.Normal(0, self.sigma2)

        log_prob1 = normal1.log_prob(w)
        log_prob2 = normal2.log_prob(w)

        mix1 = torch.log(torch.tensor(self.pi)) + log_prob1
        mix2 = torch.log(torch.tensor(1 - self.pi)) + log_prob2

        return torch.logsumexp(torch.stack([mix1, mix2]), dim=0)


class BayesianDense(nn.Module):

    def __init__(self, in_dim, out_dim, prior):
        super().__init__()

        self.prior = prior

        self.w_mu = nn.Parameter(torch.empty(out_dim, in_dim))
        self.w_rho = nn.Parameter(torch.empty(out_dim, in_dim))

        self.b_mu = nn.Parameter(torch.empty(out_dim))
        self.b_rho = nn.Parameter(torch.empty(out_dim))

        self._init_params()

    def _init_params(self):

        nn.init.kaiming_uniform_(self.w_mu)

        fan_in = self.w_mu.size(1)
        bound = 1 / math.sqrt(fan_in)

        nn.init.uniform_(self.b_mu, -bound, bound)

        rho_init = math.log(math.exp(0.1) - 1)

        self.w_rho.data.fill_(rho_init)
        self.b_rho.data.fill_(rho_init)

    def kl_term(self, sample, mu, sigma):

        q = torch.distributions.Normal(mu, sigma)
        log_q = q.log_prob(sample)

        log_p = self.prior.log_prob(sample)

        return (log_q - log_p).sum()

    def forward(self, x, sample=True):

        if sample:

            w, sigma_w = GaussianSampler.sample(self.w_mu, self.w_rho)
            b, sigma_b = GaussianSampler.sample(self.b_mu, self.b_rho)

        else:

            w = self.w_mu
            b = self.b_mu

            sigma_w = softplus(self.w_rho)
            sigma_b = softplus(self.b_rho)

        out = F.linear(x, w, b)

        kl = self.kl_term(w, self.w_mu, sigma_w)
        kl += self.kl_term(b, self.b_mu, sigma_b)

        return out, kl


class BayesianMLP(nn.Module):

    def __init__(self, input_dim, hidden_dim, output_dim, prior_cfg):
        super().__init__()

        prior = ScaleMixturePrior(
            prior_cfg["pi"],
            prior_cfg["sigma1"],
            prior_cfg["sigma2"]
        )

        self.layers = nn.ModuleList([
            BayesianDense(input_dim, hidden_dim, prior),
            BayesianDense(hidden_dim, hidden_dim, prior),
            BayesianDense(hidden_dim, output_dim, prior)
        ])

        self.output_dim = output_dim

    def forward(self, x, sample=True):

        x = x.view(x.size(0), -1)

        kl_total = 0

        for i, layer in enumerate(self.layers):

            x, kl = layer(x, sample)

            kl_total += kl

            if i < len(self.layers) - 1:
                x = torch.relu(x)

        return x, kl_total