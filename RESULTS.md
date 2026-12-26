# BrainLatent: Results

**Paper:** [doi:10.33545/27076571.2026.v7.i12a.95939](https://www.doi.org/10.33545/27076571.2026.v7.i12a.95939)

Results are for NSD subject 1 on the shared1000 test images (fMRI averaged over the 3 repeats), from a
compact 34M-parameter model trained on a single 4 GB laptop GPU. Image metrics use the CLIP medoid of
K = 4 samples on 246 test images. Retrieval uses all 1,000 test images, with 300 candidates per query.

## Best reconstructions

![Best reconstructions](figures/best_recons.png)

The four test images whose reconstructions are closest to the original, by CLIP similarity. These are
best cases, not typical ones: the median CLIP cosine similarity is 0.48 and the lowest is 0.23.
Columns: ground truth, CLIP medoid of the samples, pixel-wise mean of the samples, and per-pixel
variance across samples.

## Reconstruction quality

| Metric | BrainLatent | Chance |
|---|---|---|
| PixCorr ↑ | 0.321 | 0 |
| SSIM ↑ | 0.312 | – |
| AlexNet(2) two-way ↑ | 91.4% | 50% |
| AlexNet(5) two-way ↑ | 94.8% | 50% |
| InceptionV3 two-way ↑ | 91.7% | 50% |
| CLIP ViT-L/14 two-way ↑ | 92.7% | 50% |
| EffNet-B1 distance ↓ | 0.725 | – |
| SwAV distance ↓ | 0.406 | – |
| Image retrieval (top-1) ↑ | 43.2% | 0.33% |
| Brain retrieval (top-1) ↑ | 53.7% | 0.33% |

## Uncertainty calibration

![Uncertainty calibration](figures/calibration.png)

| Uncertainty | Error | Spearman ρ | AURC (oracle / random) | ECE |
|---|---|---|---|---|
| Pixel | 1 − SSIM | 0.683 | 0.569 (0.518 / 0.654) | 0.020 |
| Pixel | CLIP distance | 0.245 | 0.466 (0.392 / 0.488) | |
| Semantic | 1 − SSIM | −0.038 | 0.667 (0.518 / 0.654) | 0.010 |
| Semantic | CLIP distance | 0.487 | 0.438 (0.392 / 0.488) | |

Pixel uncertainty predicts structural error, and semantic uncertainty predicts semantic error, so the
two measures complement each other. For AURC, lower is better.

## Training diagnostics

![Stage 2 validation curves](figures/training_curves.png)

With a learned contrastive temperature, the validation loss rises after about 12k steps while the
validation CLIP cosine keeps improving. Checkpoints are therefore selected on validation cosine.

## Citation

If you use this code, please cite the paper:
[https://doi.org/10.33545/27076571.2026.v7.i12a.95939](https://doi.org/10.33545/27076571.2026.v7.i12a.95939)
