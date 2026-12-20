"""CFG ancestral sampler (Algorithm 2, Eqs. 2-4 of Ho & Salimans 2022) for the MNIST model.

Derived and tested on the 2D toy problem in sampling.ipynb.
Usage:
    from cfg_sampler import cond_sampling_mnist, lambda_schedule
    imgs = cond_sampling_mnist(ema, w=1.0, c=torch.arange(10), lambdas=lambda_schedule(256), v=0.3, N=10)
"""
import numpy as np
import torch


def lambda_schedule(T, lam_min=-20, lam_max=20):
    # more noise to less noise: u goes 1 -> 0, lambda goes lam_min -> lam_max
    u = np.linspace(1, 0, T)
    b = np.arctan(np.exp(-lam_max / 2))
    a = np.arctan(np.exp(-lam_min / 2)) - b
    lambdas = -2 * np.log(np.tan(a * u + b))
    return lambdas


# torch versions of get_alpha / get_sigma (same formulas, sigmoid is numerically more stable)
def get_alpha_t(lam):
    return torch.sigmoid(lam).sqrt()


def get_sigma_t(lam):
    return torch.sigmoid(-lam).sqrt()


# model : model(z, lam, c) -> eps, z and eps have shape (N, *shape), lam and c have shape (N,)
# w : guidance strength
# c : one digit (int) for all N samples or a tensor of N digits
# lambdas : increasing log SNR sequence (e.g. from lambda_schedule), λ1 = λmin, λT = λmax
# v : interpolation between the two variances (equation 4)
# N : number of samples
# null : the unconditional label (10 for MNIST)
# shape : shape of one sample, (1, 28, 28) for Rouja's model (no padding)
# clip : clip the predicted x to the data range [-1, 1] (makes sense for images, not for the toy)
# seed : for reproducible samples
@torch.no_grad()
def cond_sampling_mnist(model, w, c, lambdas, v, N, null=10, shape=(1, 28, 28), clip=True, seed=None, device=None):
    if device is None:
        # take the device of the model, plain functions run on the cpu
        device = next(model.parameters()).device if isinstance(model, torch.nn.Module) else torch.device("cpu")
    if isinstance(model, torch.nn.Module):
        model.eval()
    g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None

    lambdas = torch.as_tensor(lambdas, dtype=torch.float32, device=device)
    if isinstance(c, int):
        c = torch.full((N,), c, dtype=torch.long, device=device)
    else:
        c = torch.as_tensor(c, dtype=torch.long, device=device)
        assert c.shape == (N,), "c must be an int or have shape (N,)"
    # batched CFG: first half conditional, second half unconditional
    c_both = torch.cat([c, torch.full_like(c, null)])

    # sample z from N(0, I)
    z = torch.randn((N, *shape), device=device, generator=g)
    for i in range(len(lambdas)):
        lam = lambdas[i]
        # form the classifier free guided score at log SNR λ_t
        if w == 0:
            # (1 + 0) * e_cond - 0 * e_uncond = e_cond, so the unconditional pass is not needed (Rouja's idea)
            e = model(z, lam.expand(N), c)
        else:
            # one forward pass for both
            e_cond, e_uncond = model(torch.cat([z, z]), lam.expand(2 * N), c_both).chunk(2)
            e = (1 + w) * e_cond - w * e_uncond
        # sampling step
        alpha_lam = get_alpha_t(lam)
        x = (z - get_sigma_t(lam) * e) / alpha_lam
        if clip:
            x = x.clamp(-1, 1)
        if i == len(lambdas) - 1:
            z = x
        else:
            # equation 3 and 4
            lam_prim = lambdas[i + 1]
            exponential = torch.exp(lam - lam_prim)
            alpha_lam_prim = get_alpha_t(lam_prim)
            mean = exponential * (alpha_lam_prim / alpha_lam) * z + (1 - exponential) * alpha_lam_prim * x
            # equation 3
            sigma_tilde2 = (1 - exponential) * get_sigma_t(lam_prim)**2
            # equation 2
            sigma2 = (1 - exponential) * get_sigma_t(lam)**2
            # equation 4
            var = sigma_tilde2**(1 - v) * sigma2**v
            z = mean + var.sqrt() * torch.randn(z.shape, device=device, generator=g)

    return z
