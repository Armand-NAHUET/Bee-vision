"""Show before / after preprocessing (CLAHE) for the first images of the full dataset.

Examples:
    python preview_clahe.py
    python preview_clahe.py --preprocessings original gray clahe --n-images 3
"""

import argparse

import cv2
import matplotlib.pyplot as plt

import config
from vision.images import PREPROCESSING, crop, list_images, read_image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preprocessings", nargs="+", default=["original", "clahe"], choices=list(PREPROCESSING),
                    help='"gray" separates the effect of CLAHE from that of the grayscale conversion')
    ap.add_argument("--n-images", type=int, default=5)
    ap.add_argument("--clip-limit", type=float, default=config.CLIP_LIMIT)
    args = ap.parse_args()

    for path in list_images(config.FULL_DATASET / "images", args.n_images):
        img = read_image(path)
        if img is None:
            continue

        img = crop(img, **config.MARGINS)

        fig, axes = plt.subplots(1, len(args.preprocessings), figsize=(7 * len(args.preprocessings), 6), squeeze=False)
        fig.suptitle(path.name)

        for ax, name in zip(axes[0], args.preprocessings):
            ax.imshow(cv2.cvtColor(PREPROCESSING[name](img, args.clip_limit), cv2.COLOR_BGR2RGB))
            ax.set_title(name)
            ax.axis("off")

        plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
