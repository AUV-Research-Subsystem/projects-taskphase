import cv2
import matplotlib.pyplot as plt
from pathlib import Path


project_path = Path(__file__).resolve().parent.parent
dataset_path = project_path / "dataset"
save_path = project_path / "screenshots" / "project1" / "six_image_tests"

save_path.mkdir(parents=True, exist_ok=True)
image_files = sorted([
    p for p in dataset_path.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if len(image_files) < 6:
    raise ValueError("Please add at least 6 images to the dataset folder.")


selected_images = image_files[:6]
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

for image_path in selected_images:

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not load:", image_path.name)
        continue

    # Original
    original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Gaussian Blur
    gaussian = cv2.GaussianBlur(image, (5, 5), 0)
    gaussian = cv2.cvtColor(gaussian, cv2.COLOR_BGR2RGB)

    # Median Blur
    median = cv2.medianBlur(image, 5)
    median = cv2.cvtColor(median, cv2.COLOR_BGR2RGB)

    # Bilateral Filter
    bilateral = cv2.bilateralFilter(image, 9, 75, 75)
    bilateral = cv2.cvtColor(bilateral, cv2.COLOR_BGR2RGB)

    # Brightness adjustment
    bright = cv2.convertScaleAbs(
        image,
        alpha=1.0,
        beta=35
    )
    bright = cv2.cvtColor(bright, cv2.COLOR_BGR2RGB)

    # CLAHE
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe_result = clahe.apply(gray)

    
    results = [
        (original, "Original"),
        (gaussian, "Gaussian Blur"),
        (median, "Median Blur"),
        (bilateral, "Bilateral Filter"),
        (bright, "Brightness +35"),
        (clahe_result, "CLAHE (Grayscale)")
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for ax, (img, title) in zip(axes.flat, results):
        if len(img.shape) == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(img)

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"Project 1 Experiment: {image_path.name}",
        fontsize=15
    )

    plt.tight_layout()


    output_file = save_path / f"{image_path.stem}_comparison.png"

    plt.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_file.name)

print("\nSix-image experiments completed!")