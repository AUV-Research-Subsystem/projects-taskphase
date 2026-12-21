# AquaVision — OpenCV Image Processing Laboratory

### AUV Research Subsystem | Week 2

**Live Application:** To be added after deployment.

## 1. Introduction

AquaVision is an interactive image-processing laboratory developed using Python, OpenCV, NumPy, Matplotlib and Streamlit.

The main objective of this assignment was to understand how images are represented and processed by computers, and how different image-processing operations affect the information present in an image.

Instead of simply applying different OpenCV functions, I experimented with their parameters to understand when an operation is useful and when it can actually make the result worse.

The application consists of three projects:

- Pixel & Filter Studio
- Color & Shape Detective
- Edge & Feature Explorer

All three projects are integrated into a single Streamlit application.

## 2. Dataset

I used the UIEB (Underwater Image Enhancement Benchmark) raw underwater image dataset.

Dataset: https://www.kaggle.com/datasets/larjeck/uieb-dataset-raw

The dataset contains 950 underwater photographs. Instead of using the entire dataset, I selected 16 photographs with different colors, lighting conditions, textures and subjects.

### Selected image numbers

351, 424, 487, 557, 645, 651, 674, 690, 706, 709, 733, 734, 743, 745, 789 and 909.

The same collection was made available to all three projects through a shared image selector.

The complete dataset has not been included in the repository. It can be downloaded from the Kaggle link above.

## 3. Application Architecture

I followed a modular programming approach based on the Input–Process–Output model.

- Input: The Streamlit application receives the image and parameters from the user.
- Processing: The individual project files perform the required OpenCV operations.
- Output: The processed results are returned to the Streamlit application for display.

This separation allows the image-processing functions to be reused independently of the user interface.

### Source Files

- [Main application](app.py)
- [Project 1 — Pixel & Filter Studio](project1-pixel-filter-studio/pixel_studio.py)
- [Project 2 — Color & Shape Detective](project2-color-shape-detective/color_detective.py)
- [Project 3 — Edge & Feature Explorer](project3-edge-feature-explorer/edge_explorer.py)

---

# Project 1 — Pixel & Filter Studio

## Objective

The objective of this project was to understand the basic representation of images and experiment with different operations that modify their appearance, dimensions and pixel values.

### Features

- Image dimensions, channels and data type
- Individual pixel inspection
- RGB, grayscale and HSV channel representations
- Image resizing
- Gaussian, median and bilateral filtering
- Brightness and contrast adjustment
- Sharpening
- CLAHE
- Color histograms
- Downloading processed images

## Experiment 1 — Filter Comparison

Image number: 651

Settings:

- Gaussian kernel: 5
- Median kernel: 5
- Bilateral diameter: 5
- Bilateral sigma values: 75, 75
- Brightness: 0
- Contrast: 1.0

| Gaussian | Median | Bilateral |
|---|---|---|
| ![Gaussian](screenshots/project1/p1_gaussian_k5.png) | ![Median](screenshots/project1/p1_median_k5.png) | ![Bilateral](screenshots/project1/p1_bilateral_k5.png) |

I noticed that bilateral filtering preserved the most detail, followed by Gaussian and then median filtering.

The Gaussian result appeared quite similar to the original photograph, whereas the median filter produced a more noticeable blurring effect.

Bilateral filtering was particularly interesting because it managed to smooth the image while retaining relatively sharp boundaries.

## Experiment 2 — Failure Case

Image number: 651

Operation: Gaussian blur

Kernel size: 31 × 31

![Gaussian failure](screenshots/project1/p1_gaussian_k31_failure.png)

Increasing the kernel size from 5 to 31 almost gave the image a water-in-the-goggles effect.

The photograph became excessively blurry, and a considerable amount of useful detail disappeared.

This happened because the larger kernel considered a wider neighborhood of pixels while calculating the weighted average.

For a better result, I would test a smaller kernel or use bilateral filtering to preserve important boundaries.

## Experiment 3 — Brightness Adjustment

Image number: 690

Alpha: 1.0

Beta: 50

![Brightness adjustment](screenshots/project1/p1_brightness.png)

Increasing the brightness made darker regions more visible. However, the photograph also appeared to have a white cast over it.

This helped me understand that increasing brightness does not necessarily improve image quality. Excessive brightness can reduce the visual distinction between regions and cause pixel values to become saturated.

## Experiment 4 — CLAHE

Image number: 487

Clip limit: 2.0

Tile grid: 8 × 8

![CLAHE](screenshots/project1/p1_clahe.png)

The image appeared considerably clearer after applying CLAHE. The details were more visible, and the photograph appeared sharper.

However, CLAHE is not directly a sharpening filter. It improves local contrast, which makes existing details easier to distinguish.

## Experiment 5 — Color Spaces and Histogram

Image number: 789

![Grayscale](screenshots/project1/p1_grayscale.jpg)

![Color histogram](screenshots/project1/p1_histogram.png)

Grayscale conversion removed the color information while retaining the intensity variations and structures present in the photograph.

HSV separates color information into hue, saturation and value, allowing different properties of the image to be examined individually.

The histogram was particularly surprising to me because the photograph appeared predominantly green, but the red channel had the highest peak.

On examining the histogram more carefully, I understood that the red peak occurred near zero intensity. This meant that a large number of pixels had very little red rather than a large amount of red.

The green channel extended towards higher intensities, which was consistent with the green appearance of the photograph.

## Experiment 6 — Resizing

Image number: 709

Scale: 50%

Interpolation: INTER_AREA

![Resizing](screenshots/project1/p1_resize.png)

The image dimensions were reduced to approximately half of their original values.

Since both the width and height were reduced, the total number of pixels became approximately one-fourth of the original.

Resizing can affect fine details because multiple original pixels may contribute to a single output pixel.

## Experiment 7 — Sharpening

Image number: 745

Settings: Fixed 3 × 3 sharpening kernel, brightness 0 and contrast 1.0.

![Sharpening](screenshots/project1/p1_sharpening.png)

The sharpening operation produced sharper lines around the objects. Their outlines appeared more defined and refined compared with the original photograph.

Sharpening emphasizes existing intensity differences. It does not necessarily recover information that was originally missing.

---

# Project 2 — Color & Shape Detective

## Objective

The objective of this project was to understand how particular regions can be isolated based on their color or intensity and how their boundaries can be extracted using contours.

### Features

- Adjustable HSV ranges
- Fixed grayscale thresholding
- Binary masks
- Mask overlays
- Erosion, dilation, opening and closing
- Contour extraction and contour count

## Experiment 1 — HSV Thresholding

Image number: 557

Hue: 10–35

Saturation: 80–255

Value: 50–255

Morphology: None

![HSV thresholding](screenshots/project2/p2_hsv.png)

HSV thresholding isolated a considerable portion of the yellowish-orange coral while excluding most of the surrounding blue water.

However, some background regions with similar colors were also selected.

This showed that HSV thresholding can be useful when the intended region has a color that is distinct from its surroundings.

## Experiment 2 — Grayscale Thresholding

Image number: 557

Threshold: 127

Morphology: None

![Grayscale thresholding](screenshots/project2/p2_grayscale.png)

Compared with HSV thresholding, grayscale thresholding produced more scattered selected regions.

It was unable to isolate the colored coral as consistently because it considered intensity rather than color.

For this particular photograph, HSV was more suitable for isolating the intended colored region.

## Experiment 3 — Morphology

Image number: 789

Operation: Erosion

Kernel size: 5 × 5

![Morphology](screenshots/project2/p2_morphology.png)

Erosion was applied to modify the selected foreground regions.

Erosion shrinks white regions in a binary mask and can remove small unwanted regions. However, it can also remove useful thin structures.

The exact threshold ranges used for this saved experiment were not retained.

## Experiment 4 — Failure Case

Image number: 743

Hue: 85–130

Saturation: 50–255

Value: 30–255

Morphology: None

![Segmentation failure](screenshots/project2/p2_failure.png)

The binary mask selected a large portion of the surrounding water rather than isolating the diver and fish.

The resulting contours were irregular, and several unwanted background regions were outlined.

The likely reason was the similarity between the color values of the subjects and their surroundings.

For a better result, I would test narrower HSV ranges, particularly saturation and value. Morphological opening could also be tested to remove smaller unwanted regions, although morphology alone cannot completely solve the problem of overlapping colors.

## Additional Experiments

| Image | Settings | Observation |
|---|---|---|
| 645 | HSV: H 15–40, S 50–255, V 50–255 | The striped patterns of the fish remained visible in the binary mask and mask overlay. |
| 706 | Grayscale threshold: 100 | The darker regions of the diver's suit and tank formed a distinguishable silhouette. |
| 909 | HSV: H 20–85, S 50–255, V 50–255; Opening, k=5 | The binary mask appeared completely white, while the overlay appeared visually sharper. |

![Striped fish](screenshots/project2/p2_striped_fish.png)

![Diver silhouette](screenshots/project2/p2_diver_grayscale.png)

![Opening](screenshots/project2/p2_opening.png)

The result for image 909 was particularly interesting. Although the overlay appeared sharper to me, a completely white mask should preserve all the original pixels.

Therefore, the apparent improvement in sharpness cannot be treated as evidence of actual image enhancement without comparing the pixel values.

## Limitations

Thresholding and contours do not automatically recognize objects.

They only select regions according to numerical conditions and extract the boundaries of those regions.

A contour around a fish does not mean that the computer understands that the region represents a fish.

---

# Project 3 — Edge & Feature Explorer

## Objective

The objective of this project was to understand how intensity changes can be used to extract boundaries and how preprocessing, thresholds and image scale affect edge detection.

### Features

- Grayscale preprocessing
- Sobel gradients
- Canny edge detection
- Adjustable Canny thresholds
- Adjustable Gaussian preprocessing blur
- Image pyramid using pyrDown
- Original, grayscale and processed image comparison

## Experiment 1 — Sobel vs Canny

Image number: 557

Scale: Original

Preprocessing blur: 1 (no additional blur)

Sobel kernel: 3

Canny thresholds: 50–150

| Sobel | Canny |
|---|---|
| ![Sobel](screenshots/project3/p3_sobel.png) | ![Canny](screenshots/project3/p3_canny.png) |

I found Sobel to have a more detailed layout of the image, particularly because it retained a considerable amount of texture.

Canny produced more general lines and simplified boundaries.

Visually, Canny appeared more two-dimensional, whereas Sobel gave a greater impression of depth.

However, Sobel does not actually reconstruct three-dimensional information. The impression of depth comes from the richer gradient information present in its output.

## Experiment 2 — Useful Preprocessing Blur

Image number: 351

Method: Canny

Thresholds: 50–150

Blur: 1 and 5

Scale: Original

![Useful blur](screenshots/project3/p3_useful_blur.png)

The initial Canny image almost resembled a soil structure or a microscopic image because of the large number of small irregular edges.

At blur size 1, these irregularities were considerably more visible.

Increasing the blur size to 5 reduced many of the distracting edges.

## Experiment 3 — Blur and Fish Boundaries

Image number: 645

Method: Canny

Thresholds: 50–150

Blur: 1 and 15

Scale: Original

![Fish blur](screenshots/project3/p3_fish_blur.png)

Contrary to what I initially expected, the fish became easier to distinguish with increasing blur.

Reducing distracting details helped make their general shapes more apparent.

This showed that removing some image information can sometimes make the remaining information easier to interpret.

## Experiment 4 — Edge Thresholds

Image number: 706

Method: Canny

Blur: 1

Scale: Original

| Low thresholds: 20–60 | High thresholds: 150–250 |
|---|---|
| ![Low thresholds](screenshots/project3/p3_low_threshold.png) | ![High thresholds](screenshots/project3/p3_high_threshold.png) |

The lower threshold pair produced a more detailed image. However, the details appeared excessive and almost smudged because of the number of visible edges.

The higher threshold pair retained fewer boundaries and produced a comparatively simpler edge map.

The smudged appearance was caused by visual clutter rather than actual blurring.

## Experiment 5 — Image Pyramid

Image number: 709

Method: Canny

Thresholds: 50–150

Blur: 1

Scale: Original and Half

![Image pyramid](screenshots/project3/p3_pyramid.png)

The lines appeared finer at the original scale than at half scale.

Reducing the image dimensions changed the representation of fine structures and boundaries.

This helped me understand why the scale at which an image is processed can influence the results of an edge detection algorithm.

## Experiment 6 — Low-Contrast Sobel

Image number: 690

Sobel kernel: 3

Blur: 1

Scale: Original

![Low-contrast Sobel](screenshots/project3/p3_low_contrast.png)

The structures in the image became considerably clearer in the Sobel representation.

Grayscale conversion helped separate intensity information from color, while Sobel emphasized minute variations that were difficult to distinguish in the original photograph.

## Experiment 7 — Failure Case

Image number: 557

Method: Canny

Thresholds: 50–150

Scale: Original

Blur: 1 and 15

![Blur failure](screenshots/project3/p3_blur_failure.png)

At a blur size of 15, the image almost completely lost several fine details as the useful boundaries disappeared.

Excessive Gaussian smoothing reduced the intensity differences required for edge detection.

I would test smaller kernel sizes such as 3 or 5 to obtain a better balance between noise reduction and detail preservation.

Interestingly, the same blur size of 15 made the fish easier to distinguish in image 645 but removed useful boundaries in image 557.

This demonstrated that a particular parameter value cannot be considered universally suitable for every photograph.

---

# Assignment Questions

## 1. How does OpenCV represent a color image? What happens if BGR is treated as RGB? What do shape and dtype tell us?

OpenCV treats a color image as standard numpy array that is the numerrical interpretation of an image take in a numerical basis by the processor. If the BGR is treated as RGB then the color palette inverses for bleu and red channels, hence requiring changes. However it is also to note the OpenCV uses BGR as the standard interpretation. Shape tells us about the heigth, width and the number of channels while dtype tells us about the data type of pixels stored. For instance, uint8 represents unsigned 8 bit integer.

## 2. What did geometric transformations do to the image? How does interpolation affect fine details?

Geomteric transoformation changes the image by resizing it to 50% while decreasing the number of pixels in the image to approximately 25% of the original image

Interpolation decides how the pixel values are calculated at image resizing which could result in losing a few fine details as the processed image has a fewer pixels for interpretation.

## 3. Compare three filters on the same photograph.

I have used image 651 for the comparison of the three filters: bilateral, gaussian and median. I noticed bilateral filteral to provide the finest details among the three, the median filter to provide considerable smoothing while the gaussian filter appeared to be considerably similar to the original.

## 4. What happened when kernel size or contrast settings changed?

Changing kernel size from 5 to 31 resulted in excessive blurring and loss of useful details. The smaller kernel size produced a more balanced result. The contast settings leaned into a whitish cast with increased brightness, with excessive enchancement leading to losing the finer details. However by using CLAHE in image 487, the details were easier to distinguish.


## 5. What did grayscale, HSV and histograms help you inspect?

Grayscale helped in preserving intensity of the image despite the color absence. HSV standing for Hue, Saturation and Value helped in making color-based selections while histograms helped in identifying the distribution of pixel intensities for different color channels in the processed image. 


## 6. Compare HSV thresholding and grayscale thresholding.

HSV thresholding is more suitable for isolating regions on the basis of their color values than grayscale while grayscale is more helpful in images with regions witth distinct intensity differences. For my experiment, HSV was better suited for 743 because of similar color values, while grayscale was better for 789 as it had more contrast.


## 7. What changed when morphology was applied?

Morphology modifies the shapes of selected foreground regions. I found erosion to shrinl the white region while dilation expanded it. Opening removed the small regions while closing filled the small gaps.
In image 789, I opted for erosion which reduced the selected foreground regions. The white regions appeared to be scattered and broken into smaller parts. WHile some parts were easier to distinguish, the main subject was harder to separate from its surrounding.

## 8. What do contours represent?

Contours represent the boundaries of connected regions in a binary image. They can measure the area and determine the spatial extent using a bounding box but can't identify the objects. Similarly in my project I have used contours for boundary detection and count rather than object identification

## 9. Compare Sobel and Canny.

Sobel emphasised on intensity variations while canny produced simpler boundaries and a more general layout. I found Sobel appealed to greater sense of visual depth, almost giving off a 3d visual effect while Canny was useful in providing clearer outlines, though falling short of finer textuaral details. It gave a 2d visual status.

## 10. How did blur, thresholds and scale change the results?

In image 351, moderate blur helped in removing distracting edges. Increasing blur helps in distinguishing in some images (like image 645), however excessive blur resulted in removing finer details (like coral boundaries in image 557).
I found lower thresholds to have more details but also introduce visual clutter, whereas higher threshold missing out on some useful details.
Also, while reducing scale, the fine boundaries appeared to be affected.
The experiments showed that preprocessing and parameter selection have quite an influence on the quality of edge detection.

## 11. Which result was most surprising?

The histogram of image 789 surprised me the most. In fact, it left me astounded. The image visually appears to be predominantly green, but upon inspection red channel had the tallest histogram peak. Intially, I interpreted this as the red channel being dominant, however the peak occurred near zero intensity, which meant that a large number of pixels contained very little red. 
This helped me in understanding that the position of histogram peak is just as important as its height.

## 12. Show one failure from each project.

| Project | Image | Failure | Next experiment |
|---|---|---|---|
| Project 1 | 651 | Gaussian kernel 31 removed useful details. | Smaller kernel or bilateral filtering. |
| Project 2 | 743 | HSV selected surrounding water instead of isolating the subjects. | Narrower HSV ranges and mask refinement. |
| Project 3 | 557 | Blur size 15 removed useful coral boundaries. | Smaller preprocessing kernel. |

The main reason behind these failures was inappropriate parameter selection for the particular characteristics of the photograph.

## 13. Which results are visual judgments and which are measurements?

By theory,
Visual Judgements: Clarity, apparent sharpness, visual depth and ease of distinguishing objects.
Measurements: Image dimensions, pixel values, histogram counts and contour counts 
However, the measurements alone can't prove if the image has been enhanced or if the object has been recognised accurately.

For example, in image 909 (p2_opening), the image appears to be sharper in mask overlay yet the pixels accounted are preserved by a white mask in binary mask, indicating that no particular region had been isolated
Similarly in image 487, CLAHE made the image appear sharper, even though its primary function is to enhance local contrast rather than sharpen the image.

## 14. What are image pyramids and keypoints used for?

Image pyramids help us examine the same image at different resolutions. This helps us understand which details remain visible while which ones disappear as the image becomes smaller.
Keypoints on the other hand are like coordinates with distinctive locations, helping in identifying, comparing or matching different images on the same subject.
I implemented image-scale comparison using pyrDown in my project.

## 15. What is one OpenCV fundamental you understand well now, and one that still feels confusing?

I think one OpenCV fundamental that I am more comfortable with is filters, how changing of kernel size can affect the details present in an image and quite a significant part of edge detection (particularly Sobel and Canny). I found threshold ranges quite fascinating too.
One concept I would like to explore further is parameter selection like how to determine which parameter is most suitable without manually updating and experimenting it with different values. I believe I am quite lacking in the area of morphology though. So I will work hard to understand more about it from different sources.

---

# Conclusion

This assignment helped me understand that image processing is not simply about making a photograph look better.

Different operations preserve, modify or discard different kinds of information.

A filter that works well for one photograph may produce an undesirable result for another. Similarly, a visually clearer image does not necessarily represent a more accurate result.

The experiments also helped me understand the importance of controlled comparisons, parameter selection and failure analysis.

Through AquaVision, I was able to explore OpenCV fundamentals while also learning how to integrate independent image-processing functions into a modular interactive application.