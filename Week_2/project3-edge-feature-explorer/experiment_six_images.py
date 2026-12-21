import cv2
import matplotlib.pyplot as plt
from pathlib import Path

project_path = Path(__file__).resolve().parent.parent

dataset_path = project_path / "dataset"

save_path = (
    project_path / "screenshots" /
    "project3" / "six_image_tests"
)

save_path.mkdir(parents=True, exist_ok=True)

image_files = sorted([
    p for p in dataset_path.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if len(image_files) < 6:
    raise ValueError("At least 6 images required.")

for image_path in image_files[:6]:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Sobel
    sx = cv2.Sobel(
        gray, cv2.CV_64F, 1, 0, ksize=3
    )

    sy = cv2.Sobel(
        gray, cv2.CV_64F, 0, 1, ksize=3
    )

    sobel = cv2.convertScaleAbs(
        cv2.magnitude(sx, sy)
    )

    # Laplacian
    laplacian = cv2.Laplacian(
        gray, cv2.CV_64F
    )

    laplacian = cv2.convertScaleAbs(laplacian)

    # Canny
    canny = cv2.Canny(
        gray, 100, 200
    )

    # Gaussian blur + Canny
    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    canny_blur = cv2.Canny(
        blurred, 100, 200
    )

    original = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    results = [
        (original, "Original"),
        (gray, "Grayscale"),
        (sobel, "Sobel"),
        (laplacian, "Laplacian"),
        (canny, "Canny"),
        (canny_blur, "Canny After Blur")
    ]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    for ax, (img, title) in zip(axes.flat, results):

        if len(img.shape) == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"Edge Experiment: {image_path.name}"
    )

    plt.tight_layout()

    plt.savefig(
        save_path / f"{image_path.stem}_comparison.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", image_path.name)

print("Six-image experiments completed!")