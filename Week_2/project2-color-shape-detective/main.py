import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

project_path = Path(__file__).resolve().parent.parent

dataset_path = project_path / "dataset"
image_files = sorted([
    p for p in dataset_path.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if not image_files:
    raise ValueError("No images found!")

image_path = image_files[0]

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Image could not be loaded!")

print("Selected image:", image_path.name)

# CONVERT BGR TO HSV
hsv = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2HSV
)

# DEFINE orange COLOR RANGE
lower_orange = np.array([5, 100, 100])
upper_orange = np.array([20, 255, 255])
# CREATE BINARY MASK
mask = cv2.inRange(
    hsv,
    lower_orange,
    upper_orange
)

# EXTRACT SELECTED REGION
result = cv2.bitwise_and(
    image,
    image,
    mask=mask
)

# CREATE MASK OVERLAY
overlay = image.copy()

overlay[mask > 0] = [0, 255, 0]

overlay = cv2.addWeighted(
    image,
    0.6,
    overlay,
    0.4,
    0
)


image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

result_rgb = cv2.cvtColor(
    result,
    cv2.COLOR_BGR2RGB
)

overlay_rgb = cv2.cvtColor(
    overlay,
    cv2.COLOR_BGR2RGB
)

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

axes[0, 0].imshow(image_rgb)
axes[0, 0].set_title("Original Image")

axes[0, 1].imshow(mask, cmap="gray")
axes[0, 1].set_title("Binary Mask")

axes[1, 0].imshow(result_rgb)
axes[1, 0].set_title("Extracted Blue Regions")

axes[1, 1].imshow(overlay_rgb)
axes[1, 1].set_title("Mask Overlay")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

save_path = (
    project_path
    / "screenshots"
    / "project2"
)

save_path.mkdir(parents=True, exist_ok=True)

plt.savefig(
    save_path / "hsv_color_detection.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("HSV color detection completed!")
# GRAYSCALE THRESHOLDING
# Convert original image to grayscale
gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# 1. Fixed Thresholding
_, fixed_mask = cv2.threshold(
    gray,
    100,
    255,
    cv2.THRESH_BINARY
)

# 2. Otsu Thresholding
otsu_value, otsu_mask = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

print("Fixed Threshold: 100")
print("Otsu Threshold:", otsu_value)

#  DISPLAY COMPARISON
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

axes[0, 0].imshow(
    cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
)
axes[0, 0].set_title("Original Image")

axes[0, 1].imshow(
    mask,
    cmap="gray"
)
axes[0, 1].set_title("HSV Color Mask")

axes[1, 0].imshow(
    fixed_mask,
    cmap="gray"
)
axes[1, 0].set_title("Fixed Threshold (100)")

axes[1, 1].imshow(
    otsu_mask,
    cmap="gray"
)
axes[1, 1].set_title(
    f"Otsu Threshold ({otsu_value:.0f})"
)

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    save_path / "threshold_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
# MORPHOLOGICAL OPERATIONS
# Create a 5x5 kernel
kernel = np.ones((5, 5), np.uint8)

# 1. Erosion
erosion = cv2.erode(
    mask,
    kernel,
    iterations=1
)

# 2. Dilation
dilation = cv2.dilate(
    mask,
    kernel,
    iterations=1
)

# 3. Opening
opening = cv2.morphologyEx(
    mask,
    cv2.MORPH_OPEN,
    kernel
)

# 4. Closing
closing = cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    kernel
)


fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 10)
)

results = [
    (mask, "Original HSV Mask"),
    (erosion, "Erosion"),
    (dilation, "Dilation"),
    (opening, "Opening"),
    (closing, "Closing")
]

for ax, (img, title) in zip(axes.flat, results):
    ax.imshow(img, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

axes[1, 2].axis("off")

plt.tight_layout()

# Save experiment
plt.savefig(
    save_path / "morphological_operations.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("Morphological operations completed!")
# CONTOUR DETECTION
# Use closing mask for contour detection
contour_input = closing.copy()

contours, hierarchy = cv2.findContours(
    contour_input,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

print("\nTotal contours detected:", len(contours))

# DRAW CONTOURS
# Create a copy of original image
contour_image = image.copy()

# Draw all detected contours
cv2.drawContours(
    contour_image,
    contours,
    -1,
    (0, 255, 0),
    2
)

# CONTOUR AREA AND BOUNDING BOX
for i, contour in enumerate(contours):

    # Calculate contour area
    area = cv2.contourArea(contour)

    # Calculate bounding rectangle
    x, y, w, h = cv2.boundingRect(contour)

    # Ignore extremely small regions for annotations
    if area > 20:

        # Draw bounding rectangle
        cv2.rectangle(
            contour_image,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        # Display contour number
        cv2.putText(
            contour_image,
            f"Area: {int(area)}",
            (x, max(y - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 0),
            1
        )

        print(
            f"Contour {i + 1}: "
            f"Area={area:.2f}, "
            f"Bounding Box=({x}, {y}, {w}, {h})"
        )


contour_rgb = cv2.cvtColor(
    contour_image,
    cv2.COLOR_BGR2RGB
)

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 6)
)

axes[0].imshow(
    image_rgb
)
axes[0].set_title("Original Image")

axes[1].imshow(
    closing,
    cmap="gray"
)
axes[1].set_title("Processed Binary Mask")

axes[2].imshow(
    contour_rgb
)
axes[2].set_title("Detected Contours and Bounding Boxes")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    save_path / "contour_detection.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
