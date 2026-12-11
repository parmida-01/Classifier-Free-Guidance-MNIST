# Classifier-Free Diffusion Guidance on MNIST

A replication of **Classifier-Free Diffusion Guidance** (Jonathan Ho & Tim Salimans, 2022, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)) on the MNIST dataset.

We are a team of three. Our goal is to reproduce the paper's figures and qualitative results at MNIST scale. The paper runs on ImageNet 64×64 and 128×128. We train a smaller class-conditional diffusion model on 28×28 MNIST digits and check that classifier-free guidance shows the same behavior: as the guidance strength `w` grows, samples get more class-typical and less diverse, and sample quality trades off against diversity.

## The method in brief

Classifier-free guidance trains **one** diffusion model that is both conditional and unconditional. During training, the class label `c` is replaced by a null token with probability `p_uncond`. At sampling time, the two predictions are mixed:

$$
\tilde{\epsilon}_\theta(z_\lambda, c) = (1 + w)\,\epsilon_\theta(z_\lambda, c) - w\,\epsilon_\theta(z_\lambda)
$$

`w = 0` gives ordinary conditional sampling. Larger `w` pushes samples toward regions where the conditional model is more likely than the unconditional one. This has an effect similar to classifier guidance, but needs no separately trained classifier.

## What we plan to reproduce

| Paper result | What it shows | Our MNIST version |
|---|---|---|
| **Figure 2**: mixture of three Gaussians | How guidance changes the conditional distributions as `w` increases | 2D toy with three Gaussians and an exact (closed-form) ε*, plotted for several `w` |
| **Figures 1 and 3**: guided vs. non-guided samples | Samples become sharper and more class-typical, and less diverse, as `w` increases | Grids of MNIST digits per class over a range of `w` |
| **Figure 4 and Tables 1–2**: FID / IS against `w`, `p_uncond` and `T` | The quality–diversity trade-off, and how it depends on training and sampling settings | FID and IS curves over `w`, with a sweep over `p_uncond` and the number of sampling steps `T` (see note below) |

> **Note on metrics:** Inception-based FID/IS is not meaningful on MNIST. We plan to compute both from the features and predictions of a classifier trained on MNIST. Our numbers will therefore not be directly comparable to the paper's. We expect the *trends* to match.

## Project status

- [x] 2D Gaussian mixture toy problem with an exact conditional and unconditional ε* (a "perfect model" for debugging)
- [x] Unit test: closed-form ε* matches a finite-difference estimate of `-σ_λ ∇_z log p(z)`
- [x] CFG ancestral sampler (Algorithm 2, Eqs. 3–4) with arguments `w`, `T`, `v`
- [x] Cosine-based λ (log-SNR) schedule
- [x] Sanity check: with exact ε* and `w = 0`, sample means and standard deviations match the true Gaussians
- [ ] Reproduce Figure 2 (toy mixture over several `w`)
- [ ] Class-conditional U-Net with a null token, trained with `p_uncond` (Algorithm 1)
- [ ] Train on MNIST
- [ ] Sample grids over `w` (qualitative results)
- [ ] MNIST classifier for FID / IS
- [ ] Quantitative sweeps over `w`, `p_uncond` and `T`

## Repository layout

```
.
├── README.md
└── sampling.ipynb   # Gaussian-mixture toy, exact ε*, gradient unit test,
                     # λ schedule, CFG ancestral sampler and sanity check
```

We will add more files as the model, training and evaluation code are written.

## Setup

Python version: **3.11.0**

Current dependencies:

```bash
pip install numpy matplotlib jupyter
```

Then open `sampling.ipynb` and run all cells. The last cell runs the sampler sanity check.

PyTorch and torchvision will be added once the model and training code land.

## Conventions

- Notation follows the paper: `λ` is log-SNR, `α_λ² = sigmoid(λ)`, `σ_λ² = sigmoid(-λ)`, `z_λ = α_λ x + σ_λ ε`.
- The null (unconditional) class is the index after the last real class: `3` for the toy problem, `10` for MNIST.
- Sampling uses a λ schedule that increases from `λ_min = -20` to `λ_max = 20`.
- Each piece of the pipeline is first checked against the exact toy model before it is used with the learned model.

## Team

| Member | Area |
|---|---|
| Parmida | Toy problem, exact ε*, CFG sampler, λ schedule |
| Rouja | Diffusion model and training |
| Leena | _TBD_ |

## Open questions for the team

**Parmida**
- The paper says the ancestral sampler can be replaced by another sampler (e.g. DDIM). Do we want to replace it?

**Rouja**

**Leena**
- Reply to Parmida: do you mean replacing the original ancestral sampler in the paper with DDIM? Or are you thinking of implementing both and comparing their performance?

## Reference

```bibtex
@article{ho2022classifier,
  title   = {Classifier-Free Diffusion Guidance},
  author  = {Ho, Jonathan and Salimans, Tim},
  journal = {arXiv preprint arXiv:2207.12598},
  year    = {2022}
}
```
