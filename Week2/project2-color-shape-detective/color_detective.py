import cv2
import numpy as np

def hsv_threshold(image, lower, upper):
    hsv=cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    return cv2.inRange(
        hsv, np.array(lower), np.array(upper)
    )

def grayscale_threshold(image, threshold):
    gray=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, mask=cv2.threshold(
        gray, threshold, 255, cv2.THRESH_BINARY
    )

    return mask

def apply_morphology(mask, operation, k):
    kernel=np.ones((k,k), np.uint8)

    if operation=="Erosion":
        return cv2.erode(mask, kernel)

    elif operation=="Dilation":
        return cv2.dilate(mask, kernel)

    elif operation =="Opening":
        return cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

    elif operation=="Closing":
        return cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

    return mask

def apply_mask(image, mask):
    return cv2.bitwise_and(image, image, mask=mask)



def detect_contours(image, mask):
    contours, _=cv2.findContours(
        mask, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result=image.copy()\

    cv2.drawContours(
        result, contours, -1, (0, 255, 0), 2
    )

    return result, len(contours)