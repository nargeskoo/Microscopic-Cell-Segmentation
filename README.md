# Microscopic Cell Segmentation

Comparison of a convolutional encoder-decoder (baseline CNN) and a U-Net with skip connections for binary segmentation of nuclei in microscopy images.

## Dataset and preprocessing

The experiment uses 670 image-mask pairs from [BBBC038 / 2018 Data Science Bowl](https://bbbc.broadinstitute.org/BBBC038). Download the [training archive](https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip) and extract it into `stage1_train/`. The raw dataset is not redistributed here; consult the source for attribution and usage terms.

```bash
pip install -r requirements.txt
python prepare_data.py
python train.py --data data --epochs 15
```

Individual nucleus masks are merged into a binary foreground mask. Images are converted to grayscale and resized to 128 × 128; masks use nearest-neighbor resizing. The image-level split is 402 training, 134 validation and 134 test images (seed 42). Horizontal and vertical flips augment training pairs only.

## Training

Both architectures use Adam, binary cross-entropy plus Dice loss, batch size 8, up to 15 epochs and early stopping on validation loss. Test predictions use a fixed threshold of 0.5.

## Experimental results

Results from the completed Google Colab run, calculated over held-out test pixels:

| Metric | Baseline CNN | U-Net |
| --- | ---: | ---: |
| Dice | 87.51% | 89.98% |
| IoU | 77.79% | 81.78% |
| Precision | 90.52% | 92.01% |
| Recall | 84.69% | 88.04% |

U-Net achieved higher values across all four metrics in this run. Its IoU improved by approximately 4.00 percentage points.

### Baseline CNN predictions

![Baseline CNN predictions](results/baseline.png)

### U-Net predictions

![U-Net predictions](results/unet.png)

## Saved outputs

`results/` contains the two trained Keras models, prediction figures and `metrics.json`. To load a model for inference, use `tf.keras.models.load_model("results/unet.keras", compile=False)` with normalized grayscale inputs of shape `(N, 128, 128, 1)`.

## Limitations

This is binary semantic segmentation, not instance segmentation or individual nucleus counting. The random image-level split has not been checked for shared specimens; grouped splitting would be preferable if specimen identifiers are available. Results are from one run, without external validation. The dataset is heterogeneous and resizing can lose fine boundaries.
