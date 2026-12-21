import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Locate the dataset folder
dataset_path = Path(__file__).resolve().parent.parent / "dataset"

# Find available images
images = [
    p for p in dataset_path.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

if not images:
    raise ValueError("No images found in the dataset folder.")

# Read the first image
image_path = images[0]
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to load the image.")

# Extract image properties
height, width, channels = image.shape

print("Filename:", image_path.name)
print("Width:", width)
print("Height:", height)
print("Channels:", channels)
print("Data type:", image.dtype)
print("Shape:", image.shape)

# Convert BGR to RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#  Cropping
cropped = image_rgb[
    height // 4 : 3 * height // 4,
    width // 4 : 3 * width // 4
]

# Resizing
resized = cv2.resize(
    image_rgb,
    (width // 2, height // 2),
    interpolation=cv2.INTER_AREA
)

# Rotation
rotated = cv2.rotate(
    image_rgb,
    cv2.ROTATE_90_CLOCKWISE
)

#  Horizontal flipping
flipped = cv2.flip(image_rgb, 1)


fig, axes = plt.subplots(2, 3, figsize=(15, 9))

results = [
    (image_rgb, "Original Image"),
    (cropped, "Cropped Image"),
    (resized, "Resized Image (50%)"),
    (rotated, "Rotated Image (90 degrees)"),
    (flipped, "Horizontal Flip")
]

for ax, (img, title) in zip(axes.flat, results):
    ax.imshow(img)
    ax.set_title(title)
    ax.axis("off")

axes[1, 2].axis("off")

plt.tight_layout()


save_path = (
    dataset_path.parent
    / "screenshots"
    / "project1"
)

save_path.mkdir(parents=True, exist_ok=True)

plt.savefig(
    save_path / "geometric_transformations.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
#  GRAYSCALE CONVERSION

# Convert original BGR image into grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("\nGrayscale Information")
print("Shape:", gray.shape)
print("Data type:", gray.dtype)


plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.tight_layout()
plt.show()
#  HSV CONVERSION

# Convert BGR image to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Extract individual channels
hue = hsv[:, :, 0]
saturation = hsv[:, :, 1]
value = hsv[:, :, 2]

# Display HSV channels
plt.figure(figsize=(15, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(hue, cmap="hsv", vmin=0, vmax=179)
plt.title("Hue Channel")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(saturation, cmap="gray")
plt.title("Saturation Channel")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(value, cmap="gray")
plt.title("Value Channel")
plt.axis("off")

plt.tight_layout()
plt.show()
#  IMAGE HISTOGRAM

plt.figure(figsize=(10, 5))

colors = ("red", "green", "blue")

for i, color in enumerate(colors):

    histogram = cv2.calcHist(
        [image_rgb],
        [i],
        None,
        [256],
        [0, 256]
    )

    plt.plot(histogram, color=color, label=color.upper())

plt.title("RGB Image Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.xlim([0, 256])
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


save_path = (
    dataset_path.parent
    / "screenshots"
    / "project1"
)

save_path.mkdir(parents=True, exist_ok=True)

cv2.imwrite(
    str(save_path / "grayscale.png"),
    gray
)

cv2.imwrite(
    str(save_path / "hsv.png"),
    hsv
)

print("\nGrayscale and HSV images saved successfully!")

#  IMAGE FILTERING

# 1. Gaussian Blur
gaussian = cv2.GaussianBlur(
    image,
    (5, 5),
    0
)

# 2. Median Blur
median = cv2.medianBlur(
    image,
    5
)

# 3. Bilateral Filter
bilateral = cv2.bilateralFilter(
    image,
    9,
    75,
    75
)

# Convert BGR to RGB for Matplotlib
gaussian_rgb = cv2.cvtColor(
    gaussian, cv2.COLOR_BGR2RGB
)

median_rgb = cv2.cvtColor(
    median, cv2.COLOR_BGR2RGB
)

bilateral_rgb = cv2.cvtColor(
    bilateral, cv2.COLOR_BGR2RGB
)


fig, axes = plt.subplots(2, 2, figsize=(14, 10))

results = [
    (image_rgb, "Original Image"),
    (gaussian_rgb, "Gaussian Blur (5x5)"),
    (median_rgb, "Median Blur (5x5)"),
    (bilateral_rgb, "Bilateral Filter")
]

for ax, (img, title) in zip(axes.flat, results):
    ax.imshow(img)
    ax.set_title(title, fontsize=13)
    ax.axis("off")

plt.tight_layout()

# Save comparison
save_path = (
    dataset_path.parent
    / "screenshots"
    / "project1"
)

save_path.mkdir(parents=True, exist_ok=True)

plt.savefig(
    save_path / "filter_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("Filter comparison saved successfully!")
gaussian_3 = cv2.GaussianBlur(image, (3, 3), 0)

gaussian_5 = cv2.GaussianBlur(image, (5, 5), 0)

gaussian_15 = cv2.GaussianBlur(image, (15, 15), 0)
# BRIGHTNESS AND CONTRAST

# Original image
original = image.copy()

# Brightness adjustment
bright = cv2.convertScaleAbs(
    image,
    alpha=1.0,
    beta=50
)

# Darker image
import numpy as np

dark = np.clip(
    image.astype(np.int16) - 50, 0, 255
).astype(np.uint8)

# High contrast
high_contrast = cv2.convertScaleAbs(
    image,
    alpha=1.8,
    beta=0
)

# Low contrast
low_contrast = cv2.convertScaleAbs(
    image,
    alpha=0.5,
    beta=0
)

# Convert images to RGB
results = [
    (original, "Original"),
    (bright, "Brightness +50"),
    (dark, "Brightness -50"),
    (high_contrast, "High Contrast"),
    (low_contrast, "Low Contrast")
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9),
    constrained_layout=True
)

for ax, (img, title) in zip(axes.flat, results):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis("off")

axes[1, 2].axis("off")

plt.savefig(
    save_path / "brightness_contrast.png",
    dpi=150
)

plt.show()

# HISTOGRAM EQUALIZATION

# Convert original image to grayscale
gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# Apply histogram equalization
equalized = cv2.equalizeHist(gray)

# Display comparison
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(equalized, cmap="gray")
plt.title("Histogram Equalized")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    save_path / "histogram_equalization.png",
    dpi=150
)

plt.show()
# CLAHE
clahe = cv2.createCLAHE(
    clipLimit=4.0,
    tileGridSize=(8, 8)
)

clahe_result = clahe.apply(gray)

# Display comparison
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(equalized, cmap="gray")
plt.title("Histogram Equalization")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(clahe_result, cmap="gray")
plt.title("CLAHE")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    save_path / "clahe_comparison.png",
    dpi=150
)

plt.show()