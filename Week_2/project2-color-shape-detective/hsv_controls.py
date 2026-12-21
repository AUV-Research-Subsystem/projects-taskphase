import cv2
import numpy as np
from pathlib import Path

path = Path(__file__).resolve().parent.parent / "dataset"

image = cv2.imread(str(path / "12348.png"))

if image is None:
    raise ValueError("Image not found")

image = cv2.resize(image, (640, 360))
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

def nothing(x):
    pass

cv2.namedWindow("HSV Controls")

controls = [
    ("H Min", 90, 179),
    ("H Max", 130, 179),
    ("S Min", 50, 255),
    ("S Max", 255, 255),
    ("V Min", 40, 255),
    ("V Max", 255, 255)
]

for name, value, maximum in controls:
    cv2.createTrackbar(
        name, "HSV Controls",
        value, maximum, nothing
    )

while True:

    lower = np.array([
        cv2.getTrackbarPos("H Min", "HSV Controls"),
        cv2.getTrackbarPos("S Min", "HSV Controls"),
        cv2.getTrackbarPos("V Min", "HSV Controls")
    ])

    upper = np.array([
        cv2.getTrackbarPos("H Max", "HSV Controls"),
        cv2.getTrackbarPos("S Max", "HSV Controls"),
        cv2.getTrackbarPos("V Max", "HSV Controls")
    ])

    mask = cv2.inRange(hsv, lower, upper)

    result = cv2.bitwise_and(
        image, image, mask=mask
    )

    cv2.imshow("Original", image)
    cv2.imshow("Mask", mask)
    cv2.imshow("Result", result)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cv2.destroyAllWindows()