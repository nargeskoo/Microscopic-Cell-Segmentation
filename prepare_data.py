from pathlib import Path
import numpy as np
from PIL import Image

source = Path("stage1_train")
images_dir = Path("data/images")
masks_dir = Path("data/masks")
images_dir.mkdir(parents=True, exist_ok=True)
masks_dir.mkdir(parents=True, exist_ok=True)
count = 0
for folder in sorted(source.iterdir()):
    if not folder.is_dir():
        continue
    images = list((folder / "images").glob("*.png"))
    masks = list((folder / "masks").glob("*.png"))
    if not images or not masks:
        continue
    with Image.open(images[0]) as raw:
        image = raw.convert("RGB")
    combined = np.zeros((image.height, image.width), dtype=bool)
    for path in masks:
        with Image.open(path) as mask:
            combined |= np.array(mask.convert("L")) > 0
    filename = folder.name + ".png"
    image.save(images_dir / filename)
    Image.fromarray(combined.astype(np.uint8) * 255).save(masks_dir / filename)
    count += 1
print(f"Dataset prepared: {count} image-mask pairs")
