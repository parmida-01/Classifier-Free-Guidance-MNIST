# Classifier-Free Diffusion Guidance on MNIST and Fashion-MNIST

A small-scale replication of **Classifier-Free Diffusion Guidance** (Jonathan Ho & Tim Salimans, 2022, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)), with additional experiments that change one part of the method at a time. The paper uses ImageNet. We train small class-conditional diffusion models on MNIST and Fashion-MNIST and check whether guidance behaves in the same way.

![Samples without and with guidance](final_outputs/figures/sample_grid_w.png)

## Results at a glance

| Experiment | Result | Details |
|---|---|---|
| Guidance strength `w` and `p_uncond` | The paper's trade-off appears: more guidance raises IS and lowers diversity. Unlike in the paper, the best FID is reached **without** guidance. | [Section 1](#1-guidance-strength-and-p_uncond-paper-table-1-and-figure-4) |
| Number of sampling steps `T` | More than 128 steps bring almost nothing. | [Section 2](#2-number-of-sampling-steps-paper-table-2-and-figure-5) |
| Comparison with classifier guidance | Classifier-free guidance is better on Fashion-MNIST and for strong guidance on MNIST. For weak guidance on MNIST both are equal. Classifier guidance samples 14 % faster but needs a second network. | [Section 3](#3-comparison-with-classifier-guidance) |
| Fashion-MNIST | Same trade-off as on MNIST, with a larger effect of guidance. | [Section 4](#4-the-same-experiments-on-fashion-mnist) |
| Separate instead of joint networks | Better trade-off, but only with twice the training. A very small unconditional network is enough to match the joint model. | [Section 5](#5-separate-conditional-and-unconditional-networks) |
| Learned instead of constant `v` | Practically no difference at T = 256. | [Section 6](#6-learned-instead-of-constant-sampling-variance) |
| Other samplers (DDIM and two more) | Guidance also works with DDIM. Without guidance, samplers that add noise are clearly better. At equal IS from 9.80 to 9.90 all samplers are about equal. | [Section 7](#7-other-samplers) |

## Method

One network is trained as both the conditional and the unconditional model, by replacing the label with a null token with probability `p_uncond`. At sampling time the two predictions are mixed:

$$\tilde{\epsilon}_\theta(z_\lambda, c) = (1 + w)\,\epsilon_\theta(z_\lambda, c) - w\,\epsilon_\theta(z_\lambda, \varnothing)$$

`w = 0` is ordinary conditional sampling. Unless stated otherwise, we use the paper's ancestral sampler (Algorithm 2).

**How we measure**

| Metric | Meaning | Better |
|---|---|---|
| FID | Distance between generated and real images | lower |
| IS | Are images recognisable, and are all classes present? (maximum 10) | higher |
| Accuracy | Does our classifier see the requested class? | higher |
| Diversity | Variation within a class, relative to real images | close to 1 |

FID and IS use **our own classifier for each dataset** (test accuracy 99.21 % on MNIST, 91.77 % on Fashion-MNIST) instead of the Inception network. The numbers are therefore **not comparable with the paper**, only the trends are. Every setting uses 5,000 images. Real MNIST training images at this size reach FID 3.92 ± 0.23 and IS 9.79, so FID differences of a few tenths are not meaningful.

## What we reproduced

| Paper | Here | Same trend as in the paper? |
|---|---|---|
| Figure 2: guidance on three Gaussians | [Toy problem](#toy-problem-paper-figure-2) | Yes |
| Figures 1, 3 and 6: samples with and without guidance | [Figure above](#classifier-free-diffusion-guidance-on-mnist-and-fashion-mnist) | Yes, less variety and clearer images |
| Table 1 and Figure 4: `w` and `p_uncond` | [Section 1](#1-guidance-strength-and-p_uncond-paper-table-1-and-figure-4) | Mostly: same trade-off, but the best FID is at `w = 0` |
| Tables 1 and 2: other models for comparison | [Section 3](#3-comparison-with-classifier-guidance) | Own comparison model instead of published numbers |
| Table 2 and Figure 5: sampling steps `T` | [Section 2](#2-number-of-sampling-steps-paper-table-2-and-figure-5) | Partly: T = 256 is enough, but T = 128 is already as good |

## Replication of the paper

Notebook: [`CFG_MNIST_Complete_Pipeline.ipynb`](CFG_MNIST_Complete_Pipeline.ipynb)

### Toy problem (paper, Figure 2)

For three Gaussians the perfect noise prediction is known, so the sampler can be tested without a trained network. Guidance pushes the classes apart and makes them narrower.

![Toy problem](final_outputs/figures/toy_guidance.png)

### 1. Guidance strength and `p_uncond` (paper, Table 1 and Figure 4)

| | FID, p = 0.1 | FID, p = 0.2 | FID, p = 0.5 | IS, p = 0.1 | IS, p = 0.2 | IS, p = 0.5 |
|---|---|---|---|---|---|---|
| *Classifier guidance, best FID (w = 0.1)* | – | 4.53 | – | – | 9.687 | – |
| *Classifier guidance, best IS (w = 10)* | – | 41.01 | – | – | 9.984 | – |
| w = 0 | **4.74** | **4.54** | **4.79** | 9.625 | 9.611 | 9.508 |
| w = 0.1 | 5.24 | 4.86 | 5.00 | 9.751 | 9.730 | 9.646 |
| w = 0.2 | 7.09 | 6.42 | 6.12 | 9.835 | 9.816 | 9.742 |
| w = 0.3 | 9.54 | 8.51 | 7.90 | 9.886 | 9.867 | 9.810 |
| w = 0.4 | 12.50 | 11.06 | 10.22 | 9.920 | 9.905 | 9.857 |
| w = 0.5 | 15.57 | 13.57 | 12.33 | 9.946 | 9.940 | 9.885 |
| w = 0.6 | 18.76 | 16.12 | 14.57 | 9.962 | 9.963 | 9.920 |
| w = 0.7 | 22.07 | 18.58 | 16.86 | 9.976 | 9.971 | 9.938 |
| w = 0.8 | 25.21 | 21.13 | 19.21 | 9.983 | 9.979 | 9.956 |
| w = 0.9 | 28.45 | 23.58 | 21.39 | 9.988 | 9.984 | 9.965 |
| w = 1 | 31.44 | 25.99 | 23.51 | 9.990 | 9.986 | 9.972 |
| w = 2 | 57.56 | 45.41 | 39.99 | 9.996 | 9.996 | 9.989 |
| w = 3 | 74.95 | 58.65 | 51.44 | 9.998 | 9.997 | **9.994** |
| w = 4 | 87.73 | 68.18 | 59.30 | **9.999** | **9.998** | 9.993 |

*T = 256. Best value of each column for classifier-free guidance in bold. First two rows: our comparison model, classifier guidance ([Section 3](#3-comparison-with-classifier-guidance)).*

![FID and IS trade-off](final_outputs/figures/main_tradeoff.png)

![All metrics over w](final_outputs/figures/main_metrics.png)

- **Same as in the paper:** more guidance raises IS and lowers diversity (from slightly above that of real images to about 80 % of it).
- **Same as in the paper:** `p_uncond` = 0.1 and 0.2 are about equally good, and 0.5 gives the worst trade-off. At IS = 9.90 its FID is 14.2, compared with 10.8 to 12.2 for 0.1 and 0.2 (including a second seed), so the gap is not much larger than the variation between seeds.
- **Different from the paper:** the best FID is at `w = 0`. In the paper it is at `w = 0.1` (ImageNet 64×64) or `w = 0.3` (128×128). A likely reason is that conditional MNIST samples are already close to the real images, so guidance mainly removes variety.

### 2. Number of sampling steps (paper, Table 2 and Figure 5)

| | FID, T = 64 | FID, T = 128 | FID, T = 256 | FID, T = 1024 | IS, T = 64 | IS, T = 128 | IS, T = 256 | IS, T = 1024 |
|---|---|---|---|---|---|---|---|---|
| *Classifier guidance, best FID (w = 0.1)* | – | – | 4.53 | – | – | – | 9.687 | – |
| *Classifier guidance, best IS (w = 10)* | – | – | 41.01 | – | – | – | 9.984 | – |
| w = 0 | **4.64** | **4.26** | **4.54** | **4.40** | 9.642 | 9.600 | 9.611 | 9.610 |
| w = 0.1 | 5.33 | 4.62 | 4.86 | 4.99 | 9.755 | 9.733 | 9.730 | 9.749 |
| w = 0.2 | 7.08 | 5.94 | 6.42 | 6.52 | 9.828 | 9.815 | 9.816 | 9.834 |
| w = 0.3 | 9.45 | 7.90 | 8.51 | 8.59 | 9.877 | 9.868 | 9.867 | 9.878 |
| w = 1 | 28.34 | 26.17 | 25.99 | 26.28 | 9.986 | 9.980 | 9.986 | 9.975 |
| w = 2 | 48.53 | 45.74 | 45.41 | 44.87 | 9.995 | 9.996 | 9.996 | 9.995 |
| w = 3 | 61.17 | 58.74 | 58.65 | 57.70 | 9.998 | 9.998 | 9.997 | 9.997 |
| w = 4 | 70.31 | 68.23 | 68.18 | 66.72 | **9.998** | **9.998** | **9.998** | **9.998** |

*Model with `p_uncond` = 0.2. Best value of each column for classifier-free guidance in bold. First two rows: classifier guidance.*

![Trade-off for different T](final_outputs/figures/t_tradeoff.png)

T = 128, 256 and 1024 give almost the same results, and only T = 64 is slightly worse. The paper also finds that T = 256 is a good balance, but there T = 128 is still clearly worse for small `w`.

### 3. Comparison with classifier guidance

Notebooks: [`CFG_MNIST_Complete_Pipeline.ipynb`](CFG_MNIST_Complete_Pipeline.ipynb) and [`CFG_FashionMNIST_Complete_Pipeline.ipynb`](CFG_FashionMNIST_Complete_Pipeline.ipynb), Parts 4.3 and 4.7

**Why we do not compare with published models.** The paper puts models such as ADM and BigGAN-deep at the head of its tables. We cannot do this fairly: our FID and IS come from our own classifiers, and published results use other data, networks and sample sizes. Instead we built the most relevant competitor ourselves: **classifier guidance** (Dhariwal & Nichol, 2021, [arXiv:2105.05233](https://arxiv.org/abs/2105.05233)), the method that classifier-free guidance wants to replace.

**How it works:** a second network learns to classify **noisy** images. During sampling, its gradient moves the image towards the requested class. Diffusion model (`p_uncond` = 0.2), sampler, starting noise and evaluation are the same for both methods. The evaluation classifier is never used for guidance.

The same `w` acts more weakly with the classifier, so we compare FID at equal IS:

**MNIST**

| IS | 9.70 | 9.80 | 9.85 | 9.90 | 9.95 | 9.98 |
|---|---|---|---|---|---|---|
| FID, classifier-free guidance | 4.78 | 6.13 | 7.82 | 10.70 | **14.71** | **21.44** |
| FID, classifier guidance | **4.61** | **5.71** | **7.20** | **10.53** | 20.03 | 36.85 |

**Fashion-MNIST**

| IS | 8.20 | 8.40 | 8.60 | 8.80 | 9.00 | 9.20 | 9.40 |
|---|---|---|---|---|---|---|---|
| FID, classifier-free guidance | **3.19** | **3.68** | **4.77** | **6.56** | **9.40** | **13.41** | **20.80** |
| FID, classifier guidance | 3.29 | 3.97 | 5.34 | 7.73 | 11.05 | 16.71 | 25.40 |

*Lower FID in bold. Values between two tested `w` are interpolated.*

| MNIST | Fashion-MNIST |
|---|---|
| ![MNIST](final_outputs/figures/guidance_comparison_tradeoff.png) | ![Fashion-MNIST](final_outputs/fashion_mnist/figures/guidance_comparison_tradeoff.png) |

![Samples of both methods on Fashion-MNIST](final_outputs/fashion_mnist/figures/guidance_comparison_samples.png)

- **MNIST:** for weak guidance both methods are practically equal. The FID differences of up to 0.6 are too small to name a winner with one classifier and one seed. For strong guidance, classifier-free guidance is clearly better.
- **Fashion-MNIST:** classifier-free guidance is better at every IS, and the gap grows with the guidance strength. A likely reason is that the noisy classifier is less accurate here (91 % on clean test images, 99 % on MNIST). We did not test this separately.

**Good and bad sides**

| | Classifier-free guidance | Classifier guidance |
|---|---|---|
| Training | **+** One network, only the label is sometimes dropped | **–** Second network needed, trained on noisy images |
| Size | **+** 1.64 million parameters | **–** 2.31 million parameters, 20,000 extra training steps |
| Existing models | **–** Must be trained with label dropping | **+** Works with a class-conditional model that is already trained |
| Sampling time for 1,000 images | **–** 78 s (two passes of the diffusion model per step) | **+** 67 s (one pass, plus the smaller classifier and its gradient) |
| Quality, weak guidance | **=** on MNIST, **+** on Fashion-MNIST | **=** on MNIST, **–** on Fashion-MNIST |
| Quality, strong guidance | **+** on both | **–** on both |

This supports the main claim of the paper: guidance works without a classifier. The price is slower sampling.

### 4. The same experiments on Fashion-MNIST

Notebook: [`CFG_FashionMNIST_Complete_Pipeline.ipynb`](CFG_FashionMNIST_Complete_Pipeline.ipynb)

MNIST is very easy: IS is already 9.6 of 10 without guidance. We therefore repeated the main experiments on Fashion-MNIST (ten classes of clothing) with three newly trained models of the same size. The evaluation classifier reaches 91.8 % test accuracy. Real images reach FID 0.63 ± 0.07 and IS 8.28. **FID values must not be compared between the two datasets**, because each has its own evaluation classifier.

![Fashion-MNIST samples without and with guidance](final_outputs/fashion_mnist/figures/sample_grid_w.png)

**Guidance strength and `p_uncond`** (T = 256)

| | FID, p = 0.1 | FID, p = 0.2 | FID, p = 0.5 | IS, p = 0.1 | IS, p = 0.2 | IS, p = 0.5 |
|---|---|---|---|---|---|---|
| *Classifier guidance, best FID (w = 0.1)* | – | 3.17 | – | – | 8.148 | – |
| *Classifier guidance, best IS (w = 10)* | – | 28.99 | – | – | 9.467 | – |
| w = 0 | **2.96** | **3.09** | 3.24 | 8.057 | 8.023 | 7.899 |
| w = 0.1 | 2.98 | 3.20 | **3.15** | 8.289 | 8.222 | 8.090 |
| w = 0.2 | 3.62 | 3.72 | 3.53 | 8.471 | 8.413 | 8.271 |
| w = 0.3 | 4.69 | 4.62 | 4.28 | 8.616 | 8.582 | 8.420 |
| w = 0.4 | 6.06 | 5.77 | 5.19 | 8.763 | 8.723 | 8.566 |
| w = 0.5 | 7.64 | 7.02 | 6.28 | 8.881 | 8.845 | 8.699 |
| w = 0.6 | 9.37 | 8.48 | 7.45 | 8.987 | 8.948 | 8.802 |
| w = 0.7 | 11.20 | 10.00 | 8.71 | 9.087 | 9.034 | 8.890 |
| w = 0.8 | 13.14 | 11.50 | 9.96 | 9.169 | 9.113 | 8.968 |
| w = 0.9 | 15.07 | 13.05 | 11.20 | 9.232 | 9.186 | 9.037 |
| w = 1 | 16.96 | 14.55 | 12.40 | 9.286 | 9.243 | 9.097 |
| w = 2 | 34.02 | 28.57 | 23.76 | 9.618 | 9.594 | 9.484 |
| w = 3 | 47.69 | 40.10 | 33.07 | 9.753 | 9.744 | 9.662 |
| w = 4 | 59.08 | 49.58 | 40.41 | **9.819** | **9.817** | **9.744** |

![FID and IS trade-off on Fashion-MNIST](final_outputs/fashion_mnist/figures/main_tradeoff.png)

**Number of sampling steps** (model with `p_uncond` = 0.1, classifier guidance with 0.2)

| | FID, T = 64 | FID, T = 128 | FID, T = 256 | IS, T = 64 | IS, T = 128 | IS, T = 256 |
|---|---|---|---|---|---|---|
| *Classifier guidance, best FID (w = 0.1)* | – | – | 3.17 | – | – | 8.148 |
| *Classifier guidance, best IS (w = 10)* | – | – | 28.99 | – | – | 9.467 |
| w = 0 | 3.72 | **3.15** | **2.96** | 8.105 | 8.057 | 8.057 |
| w = 0.1 | **3.59** | 3.17 | 2.98 | 8.320 | 8.269 | 8.289 |
| w = 0.2 | 4.05 | 3.85 | 3.62 | 8.501 | 8.453 | 8.471 |
| w = 0.3 | 5.04 | 4.96 | 4.69 | 8.662 | 8.617 | 8.616 |
| w = 1 | 16.77 | 16.81 | 16.96 | 9.297 | 9.252 | 9.286 |
| w = 2 | 34.49 | 34.19 | 34.02 | 9.653 | 9.604 | 9.618 |
| w = 3 | 48.64 | 48.19 | 47.69 | 9.786 | 9.758 | 9.753 |
| w = 4 | 60.06 | 59.62 | 59.08 | **9.845** | **9.824** | **9.819** |

*Best value of each column for classifier-free guidance in bold. First two rows: classifier guidance.*

- **Same trade-off as on MNIST and in the paper,** but the effect on IS is much larger: it rises from about 8.0 to 9.8.
- **A little guidance is almost free:** from `w = 0` to `0.1`, FID changes by at most about 0.1, and accuracy rises by 2.5 to 3.1 percentage points.
- **`p_uncond` = 0.5 is the worst for weak and medium guidance,** as in the paper. For strong guidance the models are about equal.
- **T = 256 is slightly better than 64 and 128 for weak guidance.** From `w = 1` on there is almost no difference.
- **T = 1024 is left out because it is too expensive** (about 3 more GPU hours). On MNIST it gave no clear gain over T = 256 up to `w = 1`. We did not test it on Fashion-MNIST.
- **We keep `v = 0.3`, although `v = 1` is sometimes better.** At T = 256, `v = 1` gives an equal or lower FID (2.96 for both at `w = 0`, 2.69 instead of 2.98 at `w = 0.1`, 15.30 instead of 16.96 at `w = 1`). At T = 64 without guidance it is much worse (7.23 instead of 3.72). `v = 0.3` is the safer choice for all T and keeps the setup the same as on MNIST. Tested with one model (`p_uncond` = 0.1) and one seed.

## Additional experiments

Each experiment changes one part of the method and keeps the rest of the setup of the main experiment. All of them use MNIST.

### 5. Separate conditional and unconditional networks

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

### 6. Learned instead of constant sampling variance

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

### 7. Other samplers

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

- MNIST and Fashion-MNIST are simple. The results may not carry over to natural images.
- Most models were trained only once. Only the joint model with `p_uncond` = 0.2 has a second seed.
- We use 5,000 images per setting, the paper uses 50,000.
- Classifier guidance was tested with one classifier of one size. A better classifier could give a better result.
- `T` and `v` were chosen on MNIST. On Fashion-MNIST, `v = 1` gives a lower FID in some settings, so our FID values there are not the lowest possible ones.
- On MNIST, IS is close to its maximum of 10 even without guidance, so differences in IS are small.

## How to run

```bash
pip install torch torchvision numpy scipy pandas matplotlib jinja2 jupyter
```

1. **Replication:** run `CFG_MNIST_Complete_Pipeline.ipynb` from the main folder. It trains nothing. It unpacks the three trained models from `Checkpoints/` into `final_outputs/weights/`, which needs `unrar` (Linux, Colab) or `bsdtar` (included in macOS).
2. **Fashion-MNIST:** run `CFG_FashionMNIST_Complete_Pipeline.ipynb`. It also trains nothing. It unpacks the models from `checkpoints_fashionMNIST/` and downloads the images.
3. **Additional experiments:** run the other notebooks afterwards. They use the unpacked models and `final_outputs/main_sweep.csv`. The networks of Sections 5 and 6 are **not in the repository**, so `CFG_MNIST_Separate_Networks.ipynb` and `CFG_MNIST_Learned_V.ipynb` train them again on the first run.

Sampling all settings takes hours, so use a GPU. We used an RTX 2080 Ti. Finished settings are cached, and an interrupted run continues where it stopped.

## Repository layout

| File | Contents |
|---|---|
| `CFG_MNIST_Complete_Pipeline.ipynb` | **Start here.** Toy problem, model, sampler, metrics, both sweeps of the replication and the comparison with classifier guidance |
| `CFG_FashionMNIST_Complete_Pipeline.ipynb` | The same pipeline on Fashion-MNIST |
| `CFG_MNIST_Separate_Networks.ipynb` | Section 5: separate networks |
| `CFG_MNIST_Learned_V.ipynb` | Section 6: learned `v` |
| `CFG_MNIST_Samplers.ipynb` | Section 7: other samplers |
| `final_outputs/` | All result tables (`.csv`) and figures |
| `Checkpoints/`, `checkpoints_fashionMNIST/` | The three trained joint models for each dataset (multi-part archives) |
| `mnist.npz`, `mnist_classifier.pt` | MNIST data and weights of the evaluation classifier |
| `fashion_mnist_classifier.pt` | Weights of the evaluation classifier for Fashion-MNIST |
| `mnist_noisy_classifier.pt`, `fashion_mnist_noisy_classifier.pt` | Classifiers trained on noisy images, used for classifier guidance |
| `mnist_tv_results.zip` | Results of the pilot for `T` and `v`, read by `CFG_MNIST_Complete_Pipeline.ipynb` |

<details>
<summary>Earlier notebooks and files</summary>

| File | Contents |
|---|---|
| `old/cfg_mnist_20000.ipynb` | Training of the three joint models (20,000 steps each) |
| `old/cfg_mnist.ipynb` | Earlier run with 15,000 steps |
| `old/sampling.ipynb`, `old/cfg_sampler.py`, `old/figure2.png` | First version of the toy problem and the sampler |
| `old/Leena_MNIST_Train_FID_IS.ipynb`, `old/mnist_classifier.py`, `old/training_results.json` | Training of the evaluation classifier, FID and IS |
| `old/CFG_MNIST_Leena_Training_DryRun_TV.ipynb`, `old/sweeps.zip` | First combined pipeline and dry run |
| `old/Colab_MNIST_TV_Only.ipynb` | Choice of `T` and the constant `v` |

</details>

## Settings

- Joint models: U-Net with 1.64 million parameters, Adam, learning rate 2e-4, batch 128, 20,000 steps, EMA 0.999, seed 0
- λ (log-SNR) from -20 to 20, labels `0` to `9`, null label `10`
- Noisy classifiers: first half of a U-Net with 0.67 million parameters, AdamW, learning rate 2e-4, weight decay 0.05, batch 128, 20,000 steps, EMA 0.999, seed 0
- Sampling: `T = 256`, `v = 0.3`, chosen in a pilot with 1,000 images at `w = 1`

## Team

| Member | Area |
|---|---|
| Rouja | Diffusion model, training, report setup |
| Parmida | Toy problem, sampler, main and additional experiments |
| Leena | Evaluation classifier, FID / IS, sweep runner, sampling defaults |

## References

- Ho & Salimans (2022), *Classifier-Free Diffusion Guidance*, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
- Dhariwal & Nichol (2021), *Diffusion Models Beat GANs on Image Synthesis*, [arXiv:2105.05233](https://arxiv.org/abs/2105.05233)
- Nichol & Dhariwal (2021), *Improved Denoising Diffusion Probabilistic Models*, [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
- Song, Meng & Ermon (2021), *Denoising Diffusion Implicit Models*, [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Lu et al. (2022), *DPM-Solver++*, [arXiv:2211.01095](https://arxiv.org/abs/2211.01095)
