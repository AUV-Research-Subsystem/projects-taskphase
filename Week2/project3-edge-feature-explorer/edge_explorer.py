import cv2

def prepare_image(image, scale, blur):
    gray=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if scale == "Half":
        gray=cv2.pyrDown(gray)

    if blur>1:
        gray=cv2.GaussianBlur(
            gray, (blur, blur), 0
        )
    return gray


def sobel_edges(gray, k):
    sx=cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=k)
    sy=cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=k)

    magnitude=cv2.magnitude(sx, sy)
    return cv2.convertScaleAbs(magnitude)

def canny_edges(gray, low, high):
    return cv2.Canny(gray, low, high)