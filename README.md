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
| `kaggle_kernel/` | Files used to train on a Kaggle GPU (metadata, runner notebook, runner builder) |
| `requirements.txt` | Python packages |
| `data/` | Local copy of CelebA (downloaded separately, not tracked by git) |

## Results

Trained on a **Kaggle Tesla T4 GPU** with all **202,599 CelebA images**, 64x64 resolution, **30 epochs**
(about 2 hours, ~4 minutes per epoch).

| Metric | Value |
|---|---|
| FID (5,000 real vs. 5,000 generated, lower is better) | **21.5** |
| Diversity ratio (generated / real mean pairwise distance, 1.0 = as diverse as real data) | **0.95** |
| Final epoch: generator loss / discriminator loss / discriminator accuracy | 1.40 / 1.07 / 0.76 |

**Progress of the same 16 latent vectors (epochs 1, 3, 15 and 30):**

![Progress over training](generated_samples/progress_comparison.png)

**Training progression (GIF):** `generated_samples/training_progress.gif`

![Training GIF](generated_samples/training_progress.gif)

**Real (top) vs. generated (bottom):**

![Real vs generated](generated_samples/real_vs_generated.png)

**Latent space interpolation:**

![Interpolation](generated_samples/latent_interpolation.png)

**Losses:**

![Loss curves](generated_samples/loss_curves.png)

Training was stable, with no mode collapse. The losses stayed balanced (discriminator accuracy about
70%) for the first ~15 epochs. After that the discriminator slowly gained an edge (accuracy about 76% at
the end), while the samples kept improving. Most faces are coherent and diverse. About 10-20% show typical
DCGAN artifacts (asymmetric eyes, warped regions, smeared backgrounds). A full discussion is in sections
8, 11 and 12 of the notebook.

## How the notebook is organized

1. Title and introduction (how GANs work)
2. Setup and configuration (seeds, GPU check, user input)
3. Loading and preprocessing CelebA (center crop, resize to 64x64, normalize to [-1, 1], `tf.data` pipeline)
4. Generator (Dense, Reshape, 4x `Conv2DTranspose` with BatchNorm + LeakyReLU, `tanh` output)
5. Discriminator (4x strided `Conv2D` with LeakyReLU + Dropout, `Dense(1)` logit)
6. GAN losses and training step (BCE, label smoothing 0.9, two Adam optimizers with lr=0.0002, beta_1=0.5, `@tf.function`)
7. Manual training loop with `while` loops, fixed latent batch, per-epoch samples and checkpoints
8. Loss curves and discriminator accuracy
9. Progress over time (comparison figure and GIF)
10. Final faces: 8x8 grid, real vs. generated, latent space interpolation
11. Evaluation: qualitative, diversity score, FID
12. Conclusion

## Setup (local)

Requires Python 3.10 to 3.12.

```powershell
pip install -r requirements.txt
```

Download CelebA into `./data/`, using the Kaggle CLI with your own Kaggle API token:

```powershell
kaggle datasets download -d jessicali9530/celeba-dataset -p data
```

```powershell
Expand-Archive data/celeba-dataset.zip -DestinationPath data; Remove-Item data/celeba-dataset.zip
```

The images end up in `data/img_align_celeba/img_align_celeba/`. The notebook finds this folder by itself,
so no path needs to be edited.

## How to run

### Interactively (Jupyter)

```powershell
jupyter notebook face_gan.ipynb
```

The configuration cell asks for the dataset folder, image size, batch size, number of epochs,
latent dimension and number of images. Press **Enter** to keep the default value.

### Non-interactively (nbconvert, scripts, CI)

Settings come from environment variables; anything not set uses its default, so the run never blocks:

```powershell
$env:RUN_MODE="auto"; $env:GAN_NUM_IMAGES="5000"; $env:GAN_EPOCHS="10"; jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 face_gan.ipynb
```

| Variable | Meaning | Default (GPU / CPU) |
|---|---|---|
| `RUN_MODE` | `interactive` (ask with `input()`) or `auto` (no questions) | `interactive` locally, `auto` on Kaggle |
| `GAN_DATA_DIR` | folder that contains the face images | auto-detected in `./data/` or `/kaggle/input/` |
| `GAN_IMAGE_SIZE` | 32, 64 or 128 | 64 |
| `GAN_BATCH_SIZE` | batch size | 128 |
| `GAN_EPOCHS` | number of epochs | 30 / 10 |
| `GAN_LATENT_DIM` | size of the latent vector | 100 |
| `GAN_NUM_IMAGES` | number of images to use (0 = all) | 0 (all 202,599) / 5000 |
| `GAN_FID` | compute FID (1/0) | 1 / 0 |
| `GAN_FID_SAMPLES` | images used for FID | 5000 |
| `GAN_MAX_HOURS` | safety time limit for training | 9 |

> **Windows note:** TensorFlow 2.11+ cannot use an NVIDIA GPU on native Windows, so a local Windows run
> uses the CPU (about 5,000 images and 10 epochs, 15 to 20 minutes). Use Kaggle or WSL2 for full training.

### On Kaggle (free GPU)

1. Put your Kaggle API token in `~/.kaggle/` (never inside this project folder).
2. Change the username in `kaggle_kernel/kernel-metadata.json` (`"id": "<your-username>/face-gan-dcgan"`).
3. Rebuild the runner from the current notebook, push it, and download the results when it is done:

```powershell
python kaggle_kernel/build_runner.py
```

```powershell
kaggle kernels push -p kaggle_kernel
```

```powershell
kaggle kernels status <your-username>/face-gan-dcgan
```

```powershell
kaggle kernels output <your-username>/face-gan-dcgan -p output
```

CelebA is attached to the kernel as a data source. On Kaggle the notebook reads from `/kaggle/input/...`
and writes to `/kaggle/working/` automatically.

**Why a runner notebook?** `kaggle kernels output` does not return the executed notebook. The runner
executes `face_gan.ipynb` with `nbconvert` on Kaggle and saves the executed copy to `/kaggle/working`,
so it is downloaded with the images and models. Uploading `face_gan.ipynb` to Kaggle by hand also works.

## Training decisions

* **Where to train.** The local machine has an NVIDIA GTX 1650 (4 GB), but TensorFlow >= 2.11 has no GPU
  support on native Windows. The notebook was therefore tested locally on the CPU (1,000 images, 2 epochs)
  and trained on a free **Kaggle GPU** (Tesla T4).
* **Dataset.** CelebA from Kaggle (`jessicali9530/celeba-dataset`), attached to the Kaggle kernel as a data
  source and downloaded to `./data/` for local runs. 202,599 images were found and verified (178x218 RGB JPEGs).
* **All images, 30 epochs.** One epoch over all images takes about 4 minutes on a T4, so 30 epochs (about
  47,000 generator updates) fit comfortably in one Kaggle session (limit 12 h). A safety limit of 9 hours
  and checkpoints every 5 epochs protect the run. DCGANs on CelebA reach good quality after about 10-20 epochs.
  Beyond 30 epochs the discriminator becomes stronger and the gains get small.
* **CPU fallback defaults.** Without a GPU the notebook defaults to 5,000 images and 10 epochs (about
  15-20 minutes on a laptop CPU). FID is skipped on the CPU because running InceptionV3 on thousands of
  images is too slow there.
* **Preprocessing.** A center crop of 80% of the shorter side (142x142) keeps the face and removes most of
  the background, then the crop is resized to 64x64 and normalized to [-1, 1].
* **Reproducibility.** Seeds are fixed (`random`, `numpy`, `tensorflow` = 42), but GPU kernels are not fully
  deterministic. An earlier identical run reached FID 25.5 (measured with 2,000 samples) and gave visually
  similar results.

## Possible improvements

* **WGAN-GP** (Wasserstein loss with gradient penalty) for more stable training and a loss that tracks quality.
* **Spectral normalization** in the discriminator, and the **TTUR** rule (a higher learning rate for D).
* **Progressive growing** (ProGAN) or **StyleGAN / StyleGAN2** for high-resolution (256x256+) photorealistic faces.
* Exponential moving average (EMA) of the generator weights for smoother samples.
* Training longer at 128x128 with a larger model and mixed precision.

## License

MIT, see `LICENSE`. CelebA is provided for non-commercial research purposes only; see the
[CelebA website](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) for its terms.
