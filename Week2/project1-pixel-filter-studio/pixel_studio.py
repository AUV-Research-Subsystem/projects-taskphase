import cv2
import numpy as np

def load_image(file_data):
    file_bytes=np.frombuffer(
        file_data, dtype=np.uint8
    )

    image=cv2.imdecode(
        file_bytes, cv2.IMREAD_COLOR
    )

    return image

def get_image_properties(image):
    height, width, channels=image.shape

    return width, height, channels, str(image.dtype)

def convert_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def get_pixel(image, x, y):
    return image[y, x].tolist()

def convert_color_space(image, mode):

    if mode=="RGB":
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif mode=="Grayscale":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hsv_image=cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    h,s,v=cv2.split(hsv_image)

    if mode=="Hue":
        return h
    elif mode=="Saturation":
        return s
    elif mode=="Value":
        return v

def apply_filter(image, method, k):

    if method == "Gaussian Blur":
        return cv2.GaussianBlur(image, (k,k), 0)
    elif method =="Median Blur":
        return cv2.medianBlur(image, k)
    elif method=="Bilateral Filter":
        return cv2.bilateralFilter(image, k, 75, 75)
    elif method=="Sharpening":
        kernel=np.array([
            [0,-1,0],
            [-1,5,-1],
            [0,-1,0]
        ])

        return cv2.filter2D(image, -1, kernel)
    elif method =="CLAHE":
        lab=cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l,a,b=cv2.split(lab)

        clahe=cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(8,8)
        )

        l=clahe.apply(l)
        lab=cv2.merge((l,a,b))

        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return image.copy()

def adjust_brightness_contrast(image, alpha, beta):
    return np.clip(
        image.astype(np.float32)*alpha+beta,
        0,255
    ).astype(np.uint8)

def calculate_histogram(image, channel):
    return cv2.calcHist(
        [image], [channel], None, [256], [0,256]
    ).flatten()

def encode_image(image):
    success, buffer=cv2.imencode(".png", image)

    if success:
        return buffer.tobytes()

    return None

def resize_image(image, scale):
    factor = scale / 100

    return cv2.resize(
        image, None,
        fx=factor, fy=factor,
        interpolation=cv2.INTER_AREA
    )