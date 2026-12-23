# Classifier-Free Diffusion Guidance on MNIST

A small-scale replication of **Classifier-Free Diffusion Guidance** (Jonathan Ho & Tim Salimans, 2022, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)). The paper uses ImageNet; we train a small class-conditional diffusion model on MNIST and check whether guidance behaves in the same way.

## Method

One network is trained as both the conditional and the unconditional model, by replacing the label with a null token with probability `p_uncond`. At sampling time the two predictions are mixed:

$$\tilde{\epsilon}_\theta(z_\lambda, c) = (1 + w)\,\epsilon_\theta(z_\lambda, c) - w\,\epsilon_\theta(z_\lambda, \varnothing)$$

`w = 0` is ordinary conditional sampling. We use the paper's ancestral sampler (Algorithm 2, Eqs. 3–4); DDIM is not implemented.

## Status (23 December 2026)

- [x] 2D Gaussian mixture toy problem with exact ε* and a gradient check
- [x] CFG ancestral sampler and cosine-based λ schedule
- [x] Toy analogue of Figure 2 (`figure2.png`, w = 0, 1, 3, 10)
- [x] U-Net and Algorithm 1 training for `p_uncond` = 0.1, 0.2, 0.5
- [x] MNIST judge classifier (99.21 % test accuracy), MNIST-FID and MNIST-IS
- [x] Sweep runner (dry run) and choice of sampling defaults
- [ ] Main sweep over `w` × `p_uncond`
- [ ] Sweep over `T` and final sample grids
- [ ] Report (Background, Method and Training setup drafted)

## Repository layout

| File | Contents |
|---|---|
| `sampling.ipynb` | Toy problem, exact ε*, unit test, sampler checks |
| `cfg_sampler.py` | λ schedule and CFG ancestral sampler |
| `figure2.png` | Toy guidance figure |
| `cfg_mnist_20000.ipynb` | **Diffusion training used for results** (20,000 steps) |
| `cfg_mnist.ipynb` | Earlier 15,000-step run |
| `Leena_MNIST_Train_FID_IS.ipynb` | Classifier training and FID / IS functions |
| `mnist_classifier.pt`, `mnist_classifier.py` | Classifier weights (the `.py` embeds them and provides `load_model()`) |
| `training_results.json` | Classifier training history |
| `mnist.npz` | MNIST data for the classifier and evaluation |
| `CFG_MNIST_Leena_Training_DryRun_TV.ipynb` | Combined pipeline: load weights, validate metrics, dry run |
| `Colab_MNIST_TV_Only.ipynb` | Comparison of `T` and `v` on a Colab GPU |
| `sweeps.zip` | Dry-run outputs (200 samples per setting, not final results) |
| `mnist_tv_results.zip` | `T` / `v` pilot results |

## Setup

```bash
pip install torch torchvision numpy scipy matplotlib jupyter
```

The toy notebook was run with Python 3.11.0. Diffusion training and the `T` / `v` pilot were run on a Colab Tesla T4.

**Diffusion checkpoints are not in the repository.** Get `cfg_mnist_p01.pt`, `cfg_mnist_p02.pt` and `cfg_mnist_p05.pt` from the team and put them in `checkpoints/`, or retrain them.

## How to run

1. **Toy problem:** run all cells of `sampling.ipynb`.
2. **Diffusion model:** run `cfg_mnist_20000.ipynb` on a GPU, with `cfg_sampler.py` beside it. Each of the three runs takes about 33 minutes on a T4. Existing checkpoints are loaded instead of retrained. The last cell is Colab-only (it downloads the files).
3. **Classifier:** already trained. To retrain, run `Leena_MNIST_Train_FID_IS.ipynb`; its outputs go to `outputs/`.
4. **Evaluation:** `CFG_MNIST_Leena_Training_DryRun_TV.ipynb` loads saved weights by default (`RUN_TRAINING=False`). Switch on the `RUN_...` flags for the parts you want.

Loading the model and sampling:

```python
from cfg_sampler import cond_sampling_mnist, lambda_schedule

# ema: the UNet from the training notebook, loaded with a checkpoint's "ema" weights
imgs = cond_sampling_mnist(ema, w=1.0, c=3, lambdas=lambda_schedule(256), v=0.3, N=16, seed=0)
```

## Interfaces and settings

- `model(z, lam, c) -> eps`, with `z` and `eps` of shape `(B, 1, 28, 28)` (no padding)
- Labels `0`–`9`; null label `10` (the toy problem uses `3`)
- λ (log-SNR) in `[-20, 20]`; diffusion pixels in `[-1, 1]`, classifier input in `[0, 1]`
- Training: Adam, learning rate 2e-4, batch 128, 20,000 steps, EMA 0.999, seed 0
- Sampling defaults: `T = 256`, `v = 0.3` (pilot at `w = 1`, `p_uncond = 0.1`, 1,000 samples, one seed)

MNIST-FID and MNIST-IS use our own classifier, so the numbers are **not comparable** with the paper's Inception-based scores. Only the trends can be compared.

## Team

| Member | Area |
|---|---|
| Rouja | Diffusion model, training, report setup |
| Parmida | Toy problem, sampler, main experiments |
| Leena | Judge classifier, FID / IS, sweep runner, sampling defaults |

## Reference

```bibtex
@article{ho2022classifier,
  title   = {Classifier-Free Diffusion Guidance},
  author  = {Ho, Jonathan and Salimans, Tim},
  journal = {arXiv preprint arXiv:2207.12598},
  year    = {2022}
}
```
