import cv2
from pathlib import Path

path = Path(__file__).resolve().parent.parent / "dataset"

image = cv2.imread(str(path / "913_img_.png"))

if image is None:
    raise ValueError("Image not found")

image = cv2.resize(image, (640, 480))
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def nothing(x):
    pass

cv2.namedWindow("Edge Controls")

cv2.createTrackbar(
    "Lower", "Edge Controls", 100, 255, nothing
)

cv2.createTrackbar(
    "Upper", "Edge Controls", 200, 255, nothing
)

cv2.createTrackbar(
    "Blur", "Edge Controls", 0, 5, nothing
)

while True:

    lower = cv2.getTrackbarPos(
        "Lower", "Edge Controls"
    )

    upper = cv2.getTrackbarPos(
        "Upper", "Edge Controls"
    )

    blur = cv2.getTrackbarPos(
        "Blur", "Edge Controls"
    )

    processed = gray.copy()

    if blur > 0:
        kernel = 2 * blur + 1
        processed = cv2.GaussianBlur(
            gray, (kernel, kernel), 0
        )

    edges = cv2.Canny(
        processed,
        min(lower, upper),
        max(lower, upper)
    )

    cv2.imshow("Original", image)
    cv2.imshow("Edges", edges)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cv2.destroyAllWindows()