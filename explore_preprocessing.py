"""Explore preprocessing on one image: histogram, CLAHE, Fourier spectrum, low-pass filter.

Fourier filtering turned out to be of little use for this project; CLAHE (see preview_clahe.py
and compare_models.py) is the retained approach.
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np

import config
from vision.images import list_images

# Distance between the spectrum center and a bright peak: about 105 pixels
PEAK_DISTANCE = 105


def fourier_spectrum(image):
    """Centered Fourier spectrum (log scale) and its centered complex transform."""
    centered = np.fft.fftshift(np.fft.fft2(image))
    return np.log(1 + np.abs(centered)), centered


def gaussian_low_pass(image, centered, sigma):
    """Apply a Gaussian low-pass filter to the centered spectrum and go back to the image."""
    h, w = image.shape
    y, x = np.ogrid[:h, :w]
    mask = np.exp(-((x - w // 2) ** 2 + (y - h // 2) ** 2) / (2 * sigma ** 2))

    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(centered * mask)))
    return np.clip(filtered, 0, 255).astype(np.uint8)


def main():
    path = list_images(config.FULL_DATASET / "images", 1)[0]
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    # Histogram
    plt.figure("Histogram")
    plt.plot(cv2.calcHist([image], [0], None, [256], [0, 256]))
    plt.xlim([0, 256])
    plt.title("Histogram")
    plt.xlabel("Gray level")
    plt.ylabel("Number of pixels")

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=config.CLIP_LIMIT, tileGridSize=(8, 8))
    plt.figure("CLAHE")
    plt.imshow(clahe.apply(image), cmap="gray")
    plt.title("CLAHE image")
    plt.axis("off")

    # Fourier: the filter's standard deviation is well below the peak distance
    spectrum, centered = fourier_spectrum(image)
    sigma = PEAK_DISTANCE / 3

    plt.figure("Fourier spectrum")
    plt.imshow(spectrum, cmap="gray")
    plt.title("Fourier spectrum")

    plt.figure("Filtered image")
    plt.imshow(gaussian_low_pass(image, centered, sigma), cmap="gray")
    plt.title(f"Gaussian low-pass, sigma = {sigma:.0f}")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
