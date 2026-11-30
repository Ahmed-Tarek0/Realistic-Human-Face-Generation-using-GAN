# Realistic Human Face Generation using a GAN (DCGAN)

A Deep Convolutional Generative Adversarial Network (DCGAN), written in TensorFlow / Keras, that learns to
generate new 64x64 human faces from random noise. It is trained on the **CelebA** dataset (202,599 aligned
celebrity face photos).

![Final generated faces](generated_samples/final_generated_8x8.png)

## Project structure

| Path | Content |
|---|---|
| `face_gan.ipynb` | The main notebook, executed, with all outputs (explanations, code, plots, results) |
| `generated_samples/` | Sample grids per epoch, training GIF, loss plots, final 8x8 grid, interpolation, comparisons |
| `saved_models/` | Trained generator / discriminator (`*.keras`), last checkpoint weights, training history |
| `requirements.txt` | Python packages |
| `data/` | CelebA images (downloaded separately, not tracked by git) |

## Model

* **Generator:** latent vector (100) -> Dense -> Reshape to 4x4x512 -> 3 `Conv2DTranspose` layers
  (BatchNorm + LeakyReLU) -> final `Conv2DTranspose` with `tanh` -> 64x64x3 image.
* **Discriminator:** 4 strided `Conv2D` layers (LeakyReLU + Dropout) -> Flatten -> `Dense(1)` logit.
* **Training:** binary cross-entropy, label smoothing (real label 0.9), two Adam optimizers
  (lr = 0.0002, beta_1 = 0.5), manual training loop with a fixed latent batch to follow the progress.

## Results

Trained on a GPU with all **202,599 CelebA images**, 64x64 resolution, **30 epochs** (about 2 hours).

| Metric | Value |
|---|---|
| FID (5,000 real vs. 5,000 generated, lower is better) | **21.5** |
| Diversity ratio (generated / real mean pairwise distance, 1.0 = as diverse as real data) | **0.95** |
| Final epoch: generator loss / discriminator loss / discriminator accuracy | 1.40 / 1.07 / 0.76 |

**Progress of the same 16 latent vectors (epochs 1, 3, 15 and 30):**

![Progress over training](generated_samples/progress_comparison.png)

**Training progression (GIF):**

![Training GIF](generated_samples/training_progress.gif)

**Real (top) vs. generated (bottom):**

![Real vs generated](generated_samples/real_vs_generated.png)

**Latent space interpolation:**

![Interpolation](generated_samples/latent_interpolation.png)

**Losses:**

![Loss curves](generated_samples/loss_curves.png)

## Conclusion

Training was stable, with no mode collapse. The losses stayed balanced (discriminator accuracy about
70%) for the first ~15 epochs. After that the discriminator slowly gained an edge (accuracy about 76% at
the end), while the samples kept improving. Most faces are coherent and diverse. About 10-20% show typical
DCGAN artifacts (asymmetric eyes, warped regions, smeared backgrounds). A full discussion is in sections
8, 11 and 12 of the notebook.

Possible improvements: WGAN-GP or spectral normalization for more stable training, an exponential moving
average of the generator weights, and progressive growing or StyleGAN for higher-resolution faces.

## How to run

1. Install the requirements (Python 3.10 to 3.12):

   ```powershell
   pip install -r requirements.txt
   ```

2. Download the [CelebA dataset](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) and extract it
   into `./data/`, so that the images are in `data/img_align_celeba/img_align_celeba/`. The notebook finds
   this folder automatically.

3. Open the notebook and run all cells:

   ```powershell
   jupyter notebook face_gan.ipynb
   ```

   The first configuration cell asks for the settings (dataset folder, image size, batch size, epochs,
   latent dimension, number of images). Press **Enter** to keep the defaults. A GPU is strongly recommended
   for training on the full dataset.

## License

MIT, see `LICENSE`. CelebA is provided for non-commercial research purposes only; see the
[CelebA website](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) for its terms.
