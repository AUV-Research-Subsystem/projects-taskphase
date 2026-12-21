import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


project_path = Path(__file__).resolve().parent.parent
dataset_path = project_path / "dataset"

save_path = (
    project_path
    / "screenshots"
    / "project2"
    / "six_image_tests"
)

save_path.mkdir(parents=True, exist_ok=True)

# LOAD SIX IMAGES
image_files = sorted([
    p for p in dataset_path.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if len(image_files) < 6:
    raise ValueError("At least 6 images are required.")

selected_images = image_files[:6]

print("Images selected:", len(selected_images))

#  HSV PARAMETERS
lower_blue = np.array([90, 50, 40])
upper_blue = np.array([130, 255, 255])

kernel = np.ones((5, 5), np.uint8)

# PROCESS EACH IMAGE
for image_path in selected_images:

    image = cv2.imread(str(image_path))

    if image is None:
        print("Unable to load:", image_path.name)
        continue

    # 1. Original
    original = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # 2. HSV Mask
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    hsv_mask = cv2.inRange(
        hsv,
        lower_blue,
        upper_blue
    )

    # 3. Otsu Thresholding
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    otsu_value, otsu_mask = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 4. Opening
    opening = cv2.morphologyEx(
        hsv_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # 5. Closing
    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel
    )

    # 6. Contours
    contours, _ = cv2.findContours(
        closing.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_image = image.copy()

    for contour in contours:

        area = cv2.contourArea(contour)

        if area > 20:

            x, y, w, h = cv2.boundingRect(contour)

            cv2.drawContours(
                contour_image,
                [contour],
                -1,
                (0, 255, 0),
                2
            )

            cv2.rectangle(
                contour_image,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

    contour_rgb = cv2.cvtColor(
        contour_image,
        cv2.COLOR_BGR2RGB
    )

    
    results = [
        (original, "Original Image"),
        (hsv_mask, "HSV Color Mask"),
        (otsu_mask, f"Otsu Threshold ({otsu_value:.0f})"),
        (opening, "Opening"),
        (closing, "Closing"),
        (contour_rgb, "Contours and Bounding Boxes")
    ]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 10)
    )

    for ax, (img, title) in zip(axes.flat, results):

        if len(img.shape) == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"Project 2 Experiment: {image_path.name}",
        fontsize=15
    )

    plt.tight_layout()

    # Save comparison
    output_file = (
        save_path / f"{image_path.stem}_comparison.png"
    )

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"{image_path.name}: "
        f"{len(contours)} contours detected"
    )

print("\nProject 2 experiments completed!")