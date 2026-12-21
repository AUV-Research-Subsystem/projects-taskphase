import streamlit as st
import cv2
import numpy as np
import sys
import matplotlib.pyplot as plt
import re
from pathlib import Path

project1_path=(
    Path(__file__).resolve().parent
    /"project1-pixel-filter-studio"
)

sys.path.insert(0, str(project1_path))

from pixel_studio import(
    resize_image,
    load_image,
    get_image_properties,
    convert_to_rgb,
    get_pixel,
    convert_color_space,
    apply_filter,
    adjust_brightness_contrast,
    calculate_histogram,
    encode_image
)


project2_path=(
    Path(__file__).resolve().parent
    /"project2-color-shape-detective"
)

sys.path.insert(0, str(project2_path))

from color_detective import(
    hsv_threshold,
    grayscale_threshold,
    apply_morphology,
    apply_mask,
    detect_contours
)


project3_path=(
    Path(__file__).resolve().parent
    /"project3-edge-feature-explorer"
)

sys.path.insert(0, str(project3_path))

from edge_explorer import(
    prepare_image,
    sobel_edges,
    canny_edges
)

st.set_page_config(
    page_title="AquaVision",
    layout="wide"
)

st.title("AquaVision")
st.caption("OpenCV Image Processing Laboratory")

tab1, tab2, tab3, tab4 = st.tabs([
    "Pixel & Filter Studio",
    "Color & Shape Detective",
    "Edge & Feature Explorer",
    "Experiment Notes"
])

sample_folder=Path(__file__).resolve().parent/"sample_images"

sample_files=sorted([
    p for p in sample_folder.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

selected=st.sidebar.selectbox(
    "Select a UIEB sample",
    ["Upload manually"]+ [p.name for p in sample_files]
)

sample_data=None
if selected!="Upload manually":
    sample_data=(sample_folder/ selected).read_bytes()
with tab1:
    st.header("Project 1 - Pixdel & Filter Studio")

    uploaded_file= st.file_uploader(
        "Please choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if sample_data is not None or uploaded_file is not None:
        image=load_image(
            sample_data if sample_data is not None
            else uploaded_file.getvalue()
        )

        if image is None:
            st.error("Unable to read the image.")
        else:
           width,height,channels,dtype=get_image_properties(image)

           c1, c2, c3, c4= st.columns(4)


           c1.metric("Width", width)
           c2.metric("Height", height)
           c3.metric("Channels", channels)
           c4.metric("Data Type", dtype)

           st.subheader("Original Image")


           rgb_image=convert_to_rgb(image)


           st.image(rgb_image)

           st.subheader("Pixel Inspector")

           x=st.slider("X coordinate", 0, width-1, 0)
           y=st.slider("Y coordinate", 0, height-1, 0)

           pixel=get_pixel(image, x, y)
           st.write("BGR pixel values:", pixel)

           st.subheader("Color Space Explorer")

           color_mode= st.selectbox(
                "Select color space",
                ["RGB", "Grayscale", "Hue", "Saturation", "Value"]
            )

           result=convert_color_space(image, color_mode)

           left, right=st.columns(2)

           with left:
                st.image(rgb_image, caption="Original Image")

           with right:
                st.image(result, caption=color_mode)


           st.subheader("Geometric Transformation")

           scale = st.slider("Resize percentage", 10, 100, 100)

           resized = resize_image(image, scale)

           left, right = st.columns(2)

           left.image(rgb_image, caption="Original")

           right.image(
            convert_to_rgb(resized),
            caption="Resized Image"
            )

           st.write("New dimensions:", resized.shape)



           st.subheader("Filter Studio")

           method=st.selectbox(
               "Choose filter",
               [
                   "Original",
                   "Gaussian Blur",
                   "Median Blur",
                   "Bilateral Filter",
                   "Sharpening",
                   "CLAHE"
               ]
           )
           k=st.slider(
               "Kernel size", 3, 31, 5, step=2
           )

           filtered=apply_filter(image, method, k)

           st.subheader("Brightness and Contrast")

           alpha=st.slider(
               "Contrast", 0.5, 3.0, 1.0, 0.1
           )

           beta=st.slider(
               "Brightness", -100, 100,0
           )

           final=adjust_brightness_contrast(
               filtered, alpha, beta
           )

           left, right=st.columns(2)
           with left:
               st.image(rgb_image, caption="Original")

           with right:
               st.image(
                   convert_to_rgb(final),
                   caption="Processed Image"
               ) 
           st.subheader("Color Histogram")

           fig, ax=plt.subplots()

           for channel, color in enumerate(
               ["blue", "green", "red"]
           ):
               hist=calculate_histogram(final, channel)

               ax.plot(hist, color=color, label=color)

           ax.set_xlabel("Pixel Intensity")
           ax.set_ylabel("Pixel Count")
           ax.legend()

           st.pyplot(fig)
           plt.close(fig)


           st.download_button(
               "Download Processed Image",
               data=encode_image(final),
               file_name="processed_image.png",
               mime="image/png"
           )
with tab2:
    st.header("Project 2- Color & Shape Detective")
    uploaded2=st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="project2"
    )
    

    if sample_data is not None or uploaded_file is not None:
        img2=load_image(
            sample_data if sample_data is not None
            else uploaded2.getvalue()
        )
        if img2 is None:
            st.error("Unable to read image.")

        else:
            method2=st.selectbox(
                "Threshold method",
                ["HSV", "Grayscale"]
            )

            if method2=="HSV":
                h=st.slider("Hue", 0, 179, (0, 179))
                s=st.slider("Saturation", 0, 255, (0,255))
                v=st.slider("Value", 0, 255, (0, 255))

                lower=[h[0], s[0], v[0]]
                upper=[h[1], s[1], v[1]]

                mask=hsv_threshold(img2, lower, upper)

            else:
                t=st.slider("Threshold", 0, 255, 127)

                mask=grayscale_threshold(img2, t)

            operation=st.selectbox(
                "Morphology",
                ["None", "Erosion", "Dilation", "Opening", "Closing"]
                
            )

            k2=st.slider(
                "Morphology kernel", 1, 15, 3, step=2
            )

            mask=apply_morphology(mask, operation, k2)

            overlay=apply_mask(img2, mask)
            outlined,count=detect_contours(img2, mask)

            c1, c2, c3=st.columns(3)

            c1.image(convert_to_rgb(img2), caption="Original")
            c2.image(mask, caption="Binary Mask")
            c3.image(convert_to_rgb(overlay), caption="Mask Overlay")

            st.image(
                convert_to_rgb(outlined),
                caption="Detected Contours"
            )

            st.write(
                "Contour count:", count
            )

            st.info(
                "Hue: color type. Saturation: color purity. "
                "Value: brightness. Contours represent "
                "boundaries, not recognised objects. "
            )
with tab3:
    st.header("Project 3- Edge & Feature Explorer")

    uploaded3= st.file_uploader(
        "Please choose an image",
        type=["jpg", "jpeg", "png"],
        key="project3"
    )

    if sample_data is not None or uploaded3 is not None:
        img3=load_image(
            sample_data if sample_data is not None
            else uploaded3.getvalue()
        )
        if img3 is None:
            st.error("Unable to read image.")

        else:
            method3=st.selectbox(
                "Edge Method", ["Sobel", "Canny"]
            )

            scale3=st.selectbox(
                "Image scale", ["Original", "Half"]
            )

            blur3=st.slider(
                "Preprocessing blur", 1, 15, 1, step=2
            )

            gray3=prepare_image(img3, scale3, blur3)

            if method3=="Sobel":
                k3=st.selectbox(
                    "Sobel kernel", [3,5,7]
                )

                edges=sobel_edges(gray3, k3)

            else:
                low, high=st.slider(
                    "Canny thresholds",
                    0, 255, (50, 150)
                )

                edges=canny_edges(gray3, low, high)

            c1,c2,c3=st.columns(3)


            c1.image(convert_to_rgb(img3), caption="Original")
            c2.image(gray3, caption="Grayscale")
            c3.image(edges, caption=method3)

            st.write("Processing shape:", gray3.shape)
            st.info(
                "Edges represent intensity changes, "
                "not recognised objects."
            )
with tab4:
    st.header("Experiment Notes")

    report_path = Path(__file__).resolve().parent / "README.md"

    report = report_path.read_text(encoding="utf-8")

    parts = re.split(r"(!\[[^\]]*\]\([^)]+\))", report)

    for part in parts:
        match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", part)

        if match:
            caption, filename = match.groups()
            image_path = report_path.parent / filename

            if image_path.is_file():
                st.image(str(image_path), caption=caption)
            else:
                st.warning(f"Image not found: {filename}")

        else:
            st.markdown(part)