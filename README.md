# Classifier-Free Diffusion Guidance on MNIST

A small-scale replication of **Classifier-Free Diffusion Guidance** (Jonathan Ho & Tim Salimans, 2022, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)), with additional experiments that change one part of the method at a time. The paper uses ImageNet. We train a small class-conditional diffusion model on MNIST and check whether guidance behaves in the same way.

![Samples without and with guidance](final_outputs/figures/sample_grid_w.png)

## Results at a glance

| Experiment | Result | Details |
|---|---|---|
| Guidance strength `w` and `p_uncond` | The paper's trade-off appears: more guidance raises IS and lowers diversity. Unlike in the paper, the best FID is reached **without** guidance. | [Section 1](#1-guidance-strength-and-p_uncond-paper-table-1-and-figure-4) |
| Number of sampling steps `T` | More than 128 steps bring almost nothing. | [Section 2](#2-number-of-sampling-steps-paper-table-2-and-figure-5) |
| Separate instead of joint networks | Better trade-off, but only with twice the training. A very small unconditional network is enough to match the joint model. | [Section 3](#3-separate-conditional-and-unconditional-networks) |
| Learned instead of constant `v` | Practically no difference at T = 256. | [Section 4](#4-learned-instead-of-constant-sampling-variance) |
| Other samplers (DDIM and two more) | Guidance also works with DDIM. Without guidance, samplers that add noise are clearly better. At equal IS from 9.80 to 9.90 all samplers are about equal. | [Section 5](#5-other-samplers) |

## Method

One network is trained as both the conditional and the unconditional model, by replacing the label with a null token with probability `p_uncond`. At sampling time the two predictions are mixed:

$$\tilde{\epsilon}_\theta(z_\lambda, c) = (1 + w)\,\epsilon_\theta(z_\lambda, c) - w\,\epsilon_\theta(z_\lambda, \varnothing)$$

`w = 0` is ordinary conditional sampling. Unless stated otherwise, we use the paper's ancestral sampler (Algorithm 2).

**How we measure**

| Metric | Meaning | Better |
|---|---|---|
| FID | Distance between generated and real images | lower |
| IS | Are images recognisable, and are all classes present? (maximum 10) | higher |
| Accuracy | Does our classifier see the requested digit? | higher |
| Diversity | Variation within a class, relative to real images | close to 1 |

FID and IS use **our own MNIST classifier** (99.21 % test accuracy) instead of the Inception network. The numbers are therefore **not comparable with the paper**, only the trends are. Every setting uses 5,000 images. Real training images at this size reach FID 3.92 ± 0.23 and IS 9.79, so FID differences of a few tenths are not meaningful.

## What we reproduced

| Paper | Here | Same trend as in the paper? |
|---|---|---|
| Figure 2: guidance on three Gaussians | [Toy problem](#toy-problem-paper-figure-2) | Yes |
| Figures 1, 3 and 6: samples with and without guidance | [Figure above](#classifier-free-diffusion-guidance-on-mnist) | Yes, less variety and clearer images |
| Table 1 and Figure 4: `w` and `p_uncond` | [Section 1](#1-guidance-strength-and-p_uncond-paper-table-1-and-figure-4) | Mostly: same trade-off, but the best FID is at `w = 0` |
| Table 2 and Figure 5: sampling steps `T` | [Section 2](#2-number-of-sampling-steps-paper-table-2-and-figure-5) | Partly: T = 256 is enough, but T = 128 is already as good |

## Replication of the paper

Notebook: [`CFG_MNIST_Complete_Pipeline.ipynb`](CFG_MNIST_Complete_Pipeline.ipynb)

### Toy problem (paper, Figure 2)

For three Gaussians the perfect noise prediction is known, so the sampler can be tested without a trained network. Guidance pushes the classes apart and makes them narrower.

![Toy problem](final_outputs/figures/toy_guidance.png)

### 1. Guidance strength and `p_uncond` (paper, Table 1 and Figure 4)

| w | FID, p = 0.1 | FID, p = 0.2 | FID, p = 0.5 | IS, p = 0.1 | IS, p = 0.2 | IS, p = 0.5 |
|---|---|---|---|---|---|---|
| 0 | **4.74** | **4.54** | **4.79** | 9.625 | 9.611 | 9.508 |
| 0.1 | 5.24 | 4.86 | 5.00 | 9.751 | 9.730 | 9.646 |
| 0.2 | 7.09 | 6.42 | 6.12 | 9.835 | 9.816 | 9.742 |
| 0.3 | 9.54 | 8.51 | 7.90 | 9.886 | 9.867 | 9.810 |
| 0.4 | 12.50 | 11.06 | 10.22 | 9.920 | 9.905 | 9.857 |
| 0.5 | 15.57 | 13.57 | 12.33 | 9.946 | 9.940 | 9.885 |
| 0.6 | 18.76 | 16.12 | 14.57 | 9.962 | 9.963 | 9.920 |
| 0.7 | 22.07 | 18.58 | 16.86 | 9.976 | 9.971 | 9.938 |
| 0.8 | 25.21 | 21.13 | 19.21 | 9.983 | 9.979 | 9.956 |
| 0.9 | 28.45 | 23.58 | 21.39 | 9.988 | 9.984 | 9.965 |
| 1 | 31.44 | 25.99 | 23.51 | 9.990 | 9.986 | 9.972 |
| 2 | 57.56 | 45.41 | 39.99 | 9.996 | 9.996 | 9.989 |
| 3 | 74.95 | 58.65 | 51.44 | 9.998 | 9.997 | **9.994** |
| 4 | 87.73 | 68.18 | 59.30 | **9.999** | **9.998** | 9.993 |

*T = 256. Best value of each column in bold.*

![FID and IS trade-off](final_outputs/figures/main_tradeoff.png)

![All metrics over w](final_outputs/figures/main_metrics.png)

- **Same as in the paper:** more guidance raises IS and lowers diversity (from slightly above that of real images to about 80 % of it).
- **Same as in the paper:** `p_uncond` = 0.1 and 0.2 are about equally good, and 0.5 gives the worst trade-off. At IS = 9.90 its FID is 14.2, compared with 10.8 to 12.2 for 0.1 and 0.2 (including a second seed), so the gap is not much larger than the variation between seeds.
- **Different from the paper:** the best FID is at `w = 0`. In the paper it is at `w = 0.1` (ImageNet 64×64) or `w = 0.3` (128×128). A likely reason is that conditional MNIST samples are already close to the real images, so guidance mainly removes variety.

### 2. Number of sampling steps (paper, Table 2 and Figure 5)

| w | FID, T = 64 | FID, T = 128 | FID, T = 256 | FID, T = 1024 | IS, T = 64 | IS, T = 128 | IS, T = 256 | IS, T = 1024 |
|---|---|---|---|---|---|---|---|---|
| 0 | **4.64** | **4.26** | **4.54** | **4.40** | 9.642 | 9.600 | 9.611 | 9.610 |
| 0.1 | 5.33 | 4.62 | 4.86 | 4.99 | 9.755 | 9.733 | 9.730 | 9.749 |
| 0.2 | 7.08 | 5.94 | 6.42 | 6.52 | 9.828 | 9.815 | 9.816 | 9.834 |
| 0.3 | 9.45 | 7.90 | 8.51 | 8.59 | 9.877 | 9.868 | 9.867 | 9.878 |
| 1 | 28.34 | 26.17 | 25.99 | 26.28 | 9.986 | 9.980 | 9.986 | 9.975 |
| 2 | 48.53 | 45.74 | 45.41 | 44.87 | 9.995 | 9.996 | 9.996 | 9.995 |
| 3 | 61.17 | 58.74 | 58.65 | 57.70 | 9.998 | 9.998 | 9.997 | 9.997 |
| 4 | 70.31 | 68.23 | 68.18 | 66.72 | **9.998** | **9.998** | **9.998** | **9.998** |

*Model with `p_uncond` = 0.2. Best value of each column in bold.*

![Trade-off for different T](final_outputs/figures/t_tradeoff.png)

T = 128, 256 and 1024 give almost the same results, and only T = 64 is slightly worse. The paper also finds that T = 256 is a good balance, but there T = 128 is still clearly worse for small `w`.

## Additional experiments

Each experiment changes one part of the method and keeps the rest of the setup of the main experiment.

### 3. Separate conditional and unconditional networks

Notebook: [`CFG_MNIST_Separate_Networks.ipynb`](CFG_MNIST_Separate_Networks.ipynb)

**Question:** the paper trains one network for both tasks and concludes that the unconditional task needs only a small part of its capacity. What happens with two separate networks, and how small can the unconditional one be?

| Model | FID, w = 0 | FID, w = 0.3 | FID, w = 1 | FID, w = 4 | FID at IS = 9.90 |
|---|---|---|---|---|---|
| Joint, `p_uncond` = 0.1 | 4.74 | 9.54 | 31.44 | 87.73 | 11.0 |
| Joint, `p_uncond` = 0.2 | 4.54 | 8.51 | 25.99 | 68.18 | 10.8 |
| Joint, `p_uncond` = 0.5 | 4.79 | 7.90 | 23.51 | 59.30 | 14.2 |
| Joint, `p_uncond` = 0.2, second seed | 4.58 | 8.59 | 26.86 | 69.10 | 12.2 |
| **Separate, both full size** | 4.35 | 6.08 | 12.53 | 18.46 | 7.5 |
| Separate, same training budget as joint 0.2 | 4.74 | 9.21 | 26.13 | 43.07 | 11.0 |
| Conditional half of joint 0.2 + separate unconditional network | 4.54 | 6.67 | 14.56 | 23.19 | 9.1 |
| Separate, unconditional network with 25 % of the parameters | 4.35 | 6.61 | 14.88 | 21.99 | 8.1 |
| Separate, unconditional network with 6 % | 4.35 | 8.35 | 23.55 | 39.07 | 9.5 |
| Separate, unconditional network with 1.6 % | 4.35 | 11.80 | 34.25 | 45.87 | 11.3 |

*The last column is the fairest comparison, because the same `w` can act more strongly in one model than in another. Two joint models that differ only in the seed are up to about 4 points apart at equal IS.*

![Separate and joint networks](final_outputs/separate/figures/q1_separate_vs_joint.png)

![Size of the unconditional network](final_outputs/separate/figures/q2_capacity.png)

- **Two full-size networks have the best trade-off, but they need twice the training.** With the same training budget, the pair is only about as good as the joint model.
- **The unconditional task needs little capacity to match the joint model.** 1.6 % of the parameters are enough. This supports the paper. More capacity still helps, up to about 25 %.
- **Strong guidance is less reliable with separate networks.** At `w = 4` some digits show specks and broken strokes, so the low FID there does not mean better images.

![Samples with strong guidance](final_outputs/separate/figures/samples_strong_guidance.png)

### 4. Learned instead of constant sampling variance

Notebook: [`CFG_MNIST_Learned_V.ipynb`](CFG_MNIST_Learned_V.ipynb)

**Question:** `v` controls how much noise the sampler adds in each step. The paper uses one constant (here 0.3). Nichol & Dhariwal (2021, [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)) let the network predict it. We add a small head that predicts `v` for every pixel and keep the noise prediction of the joint model (`p_uncond` = 0.2) frozen.

| w | FID, constant v = 0.3 | FID, learned v | IS, constant v = 0.3 | IS, learned v |
|---|---|---|---|---|
| 0 | 4.54 | 4.56 | 9.611 | 9.611 |
| 0.1 | 4.86 | 4.85 | 9.730 | 9.729 |
| 0.3 | 8.51 | 8.44 | 9.867 | 9.866 |
| 1 | 25.99 | 25.80 | 9.986 | 9.986 |
| 2 | 45.41 | 45.14 | 9.996 | 9.996 |
| 4 | 68.18 | 67.84 | 9.998 | 9.998 |

![Learned v for one image](final_outputs/learned_v/figures/learned_v_maps.png)

- **No practical difference at T = 256.** FID changes by less than 1 % for all 14 values of `w`.
- **The network does learn a sensible pattern:** `v` is near 0 in the background and high at the edges of the digit.
- **Reason:** with 256 small steps, going from `v = 0` to `v = 1` changes the added noise by less than 5 % in 92 % of the steps. With fewer steps `v` could matter more. We did not test this.

### 5. Other samplers

Notebook: [`CFG_MNIST_Samplers.ipynb`](CFG_MNIST_Samplers.ipynb)

**Question:** the paper notes in Algorithm 2 that the sampling step "could be replaced by another sampler, e.g. DDIM". What changes if we do that? Model (`p_uncond` = 0.2), number of steps (T = 256) and starting noise stay the same.

| Sampler | Adds noise in each step? | Order |
|---|---|---|
| Ancestral (the paper's sampler) | yes | 1 |
| DDIM ([Song et al., 2021](https://arxiv.org/abs/2010.02502)) | no | 1 |
| DPM-Solver++(2M) ([Lu et al., 2022](https://arxiv.org/abs/2211.01095)) | no | 2 |
| SDE-DPM-Solver++(2M) (same paper) | yes | 2 |

| w | FID, ancestral | FID, DDIM | FID, DPM-Solver++(2M) | FID, SDE-DPM-Solver++(2M) | IS, ancestral | IS, DDIM |
|---|---|---|---|---|---|---|
| 0 | **4.54** | 8.91 | 8.83 | **4.51** | 9.611 | 9.392 |
| 0.1 | 4.86 | 6.26 | 6.22 | 4.76 | 9.730 | 9.564 |
| 0.2 | 6.42 | **5.57** | **5.55** | 6.22 | 9.816 | 9.701 |
| 0.3 | 8.51 | 6.17 | 6.15 | 8.25 | 9.867 | 9.793 |
| 0.5 | 13.57 | 9.43 | 9.42 | 13.15 | 9.940 | 9.895 |
| 1 | 25.99 | 22.09 | 22.07 | 25.27 | 9.986 | 9.968 |
| 2 | 45.41 | 45.89 | 45.81 | 44.42 | 9.996 | 9.992 |
| 4 | 68.18 | 75.82 | 75.78 | 67.04 | 9.998 | 9.998 |

*Best FID of each sampler in bold.*

![Comparison of the samplers](final_outputs/samplers/figures/samplers.png)

*DDIM is hidden behind DPM-Solver++(2M), because their results are almost identical.*

- **Guidance works with all four samplers** and has the same effect: higher IS, less diversity.
- **Without guidance, added noise helps:** FID is 4.5 with noise and 8.8 to 8.9 without.
- **DDIM and DPM-Solver++ need a little guidance:** their best FID is at `w = 0.2`. The paper also finds its best FID at a small `w`.
- **The lower FID of DDIM for `w` from 0.2 to 1 is not a real advantage.** Guidance acts more weakly there, so IS is lower too. At equal IS from 9.80 to 9.90 all samplers are about equally good.
- **First and second order give almost the same results,** because 256 steps are already accurate enough. DDIM and DPM-Solver++ were designed for fewer steps, which we did not test.

## Limitations

- MNIST is simple. The results may not carry over to natural images.
- Most models were trained only once. Only the joint model with `p_uncond` = 0.2 has a second seed.
- We use 5,000 images per setting, the paper uses 50,000.
- IS is close to its maximum of 10 even without guidance, so differences in IS are small.

## How to run

```bash
pip install torch torchvision numpy scipy pandas matplotlib jinja2 jupyter
```

1. **Replication:** run `CFG_MNIST_Complete_Pipeline.ipynb` from the main folder. It trains nothing. It unpacks the three trained models from `Checkpoints/` into `final_outputs/weights/`, which needs `unrar` (Linux, Colab) or `bsdtar` (included in macOS).
2. **Additional experiments:** run the other notebooks afterwards. They use the unpacked models and `final_outputs/main_sweep.csv`. The networks of Sections 3 and 4 are **not in the repository**, so `CFG_MNIST_Separate_Networks.ipynb` and `CFG_MNIST_Learned_V.ipynb` train them again on the first run.

Sampling all settings takes hours, so use a GPU. We used an RTX 2080 Ti. Finished settings are cached, and an interrupted run continues where it stopped. The `run_*.sh` files are the Slurm scripts for our cluster and contain paths that must be adapted.

## Repository layout

| File | Contents |
|---|---|
| `CFG_MNIST_Complete_Pipeline.ipynb` | **Start here.** Toy problem, model, sampler, metrics and both sweeps of the replication |
| `CFG_MNIST_Separate_Networks.ipynb` | Section 3: separate networks |
| `CFG_MNIST_Learned_V.ipynb` | Section 4: learned `v` |
| `CFG_MNIST_Samplers.ipynb` | Section 5: other samplers |
| `final_outputs/` | All result tables (`.csv`) and figures |
| `Checkpoints/` | The three trained joint models (multi-part RAR) |
| `mnist.npz`, `mnist_classifier.pt` | MNIST data and weights of the evaluation classifier |
| `run_*.sh` | Slurm scripts of the additional experiments |

<details>
<summary>Earlier notebooks and files</summary>

| File | Contents |
|---|---|
| `cfg_mnist_20000.ipynb` | Training of the three joint models (20,000 steps each) |
| `cfg_mnist.ipynb` | Earlier run with 15,000 steps |
| `sampling.ipynb`, `cfg_sampler.py`, `figure2.png` | First version of the toy problem and the sampler |
| `Leena_MNIST_Train_FID_IS.ipynb`, `mnist_classifier.py`, `training_results.json` | Training of the evaluation classifier, FID and IS |
| `CFG_MNIST_Leena_Training_DryRun_TV.ipynb`, `sweeps.zip` | First combined pipeline and dry run |
| `Colab_MNIST_TV_Only.ipynb`, `mnist_tv_results.zip` | Choice of `T` and the constant `v` |

</details>

## Settings

- Joint models: U-Net with 1.64 million parameters, Adam, learning rate 2e-4, batch 128, 20,000 steps, EMA 0.999, seed 0
- λ (log-SNR) from -20 to 20, labels `0` to `9`, null label `10`
- Sampling: `T = 256`, `v = 0.3`, chosen in a pilot with 1,000 images at `w = 1`

## Team

| Member | Area |
|---|---|
| Rouja | Diffusion model, training, report setup |
| Parmida | Toy problem, sampler, main and additional experiments |
| Leena | Evaluation classifier, FID / IS, sweep runner, sampling defaults |

## References

- Ho & Salimans (2022), *Classifier-Free Diffusion Guidance*, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
- Nichol & Dhariwal (2021), *Improved Denoising Diffusion Probabilistic Models*, [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
- Song, Meng & Ermon (2021), *Denoising Diffusion Implicit Models*, [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Lu et al. (2022), *DPM-Solver++*, [arXiv:2211.01095](https://arxiv.org/abs/2211.01095)
