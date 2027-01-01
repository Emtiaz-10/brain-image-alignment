# Brain Image Alignment Under Noise

How well can a neural network align brain images when they are noisy, and does
cleaning or segmenting them first help?

We trained a Spatial Transformer Network (STN) in PyTorch to align slices from the
Allen Mouse Brain Atlas, then tested it under five noise types, five denoising
filters and several segmentation methods.

**Team project, Neuromatch Academy (Deep Learning).**

## Key findings

- **Clean images align well:** Dice 0.977, with an average landmark error of 1.9 pixels.
- **Noise type matters:** at the tested settings, Rician noise was the most damaging
  (16.2 px error), while speckle and Poisson noise had almost no effect.
- **Median filtering helped most:** on Gaussian noise (σ = 0.15), a 3×3 median filter
  cut landmark error from 8.5 to 5.2 px. The other four filters did not reduce it.
- **Segmenting first gave mixed results:** simple Otsu thresholding slightly improved
  Dice under noise. Learned segmenters trained only on clean images did worse than
  using the raw image.

## Results

| Test condition | Dice ↑ | Landmark error (px) ↓ |
|---|---|---|
| Clean | 0.977 | 1.9 |
| Gaussian noise, σ = 0.10 | 0.929 | 6.3 |
| Gaussian noise, σ = 0.15 | 0.908 | 8.5 |
| Gaussian noise, σ = 0.15 + median filter | 0.942 | 5.2 |
| Rician noise, strength 0.10 | 0.827 | 16.2 |

Dice measures overlap of the whole-brain outline, not individual brain regions.

## Method

- **Data:** 263 coronal slices at 50 µm, with 111 for training, 24 for validation and
  24 for testing. Gaps between the splits keep near-identical neighbours apart.
- **Task:** recover a random rotation (±15°), shift (±10%) and scaling (±10%).
- **Model:** a CNN with 2.5M parameters that predicts an affine transform.

## Limitations

- Misalignments are synthetic: each slice is aligned to a shifted copy of itself.
- Results come from one training run and 24 test slices, so small differences may not
  be meaningful.
- The segmentation models had a shorter training limit (40 epochs, against 150), so
  that comparison is not fully even.

## Explore

- [Notebook with code and outputs](Project/Notebook/brain-image-alignment.ipynb)
- [Detailed write-up](Project/README.md)

```bash
pip install torch torchvision numpy matplotlib scipy scikit-image tqdm
```

The notebook was run on Google Colab with a T4 GPU. Update the data path before
running it elsewhere.

## Team

Nazila Ahmadi Daryakenari, Emtiaz Ahmed Shawon, Syl Wang, Olatokun Akano,
Ajmal Rishdin, Jeremiah Daniel

Data: Allen Institute for Brain Science, [Allen Mouse Brain Atlas](https://mouse.brain-map.org)
