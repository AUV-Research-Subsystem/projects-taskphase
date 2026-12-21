# Week 2: OpenCV Image Lab

Three small experiments on underwater images: filters, colour masks and contours, and edges.

## Project 1: Pixel & Filter Studio

Code: [`project1-pixel-filter-studio/`](project1-pixel-filter-studio/)

The scripts print width, height, channels, data type and shape, convert BGR to RGB for display, and apply crop, resize, rotate, flip, blurs, brightness/contrast, equalization and CLAHE.

![Filters](screenshots/project1/filter_comparison.png)
*`12290.png`: Gaussian 5×5, median 5×5, bilateral (d=9, sigmaColor=75, sigmaSpace=75).*

![Geometry](screenshots/project1/geometric_transformations.png)
*`12290.png`: centre crop (middle half of width and height), 50% resize with `INTER_AREA`, 90° clockwise rotation, horizontal flip.*

![Contrast](screenshots/project1/clahe_comparison.png)
*`12290.png`: grayscale, histogram equalization, CLAHE (8×8 tiles; single-image clip limit reported as 4.0 in the original notes).*

![Failure](screenshots/project1/histogram_equalization.png)
*Failure, `12290.png`: global equalization turns the dark water into blocky bands and washes out the sharks.*

Negative brightness adjustment was performed using signed arithmetic and clipping pixel values to the range [0, 255] to prevent incorrect intensity values.
Six-image tests (Gaussian 5×5, median 5, bilateral 9/75/75, brightness +35, CLAHE clipLimit=2.0):

| | |
|---|---|
| ![](screenshots/project1/six_image_tests/12290_comparison.png) | ![](screenshots/project1/six_image_tests/12324_comparison.png) |
| ![](screenshots/project1/six_image_tests/12348_comparison.png) | ![](screenshots/project1/six_image_tests/911_img__comparison.png) |
| ![](screenshots/project1/six_image_tests/912_img__comparison.png) | ![](screenshots/project1/six_image_tests/913_img__comparison.png) |

## Project 2: Color & Shape Detective

Code: [`project2-color-shape-detective/`](project2-color-shape-detective/)

HSV has three parts. **Hue** is the colour family (0–179 in OpenCV), **saturation** is how strong the colour is, and **value** is how bright it is.

Two HSV ranges were tested: **green** (35,50,40)–(85,255,255) on `12290.png`, and **blue** (90,50,40)–(130,255,255) on six images.

![HSV mask](screenshots/project2/hsv_color_detection.png)
*`12290.png`, green range: original, mask, extracted pixels and overlay.*

![Thresholds](screenshots/project2/threshold_comparison.png)
*`12290.png`: green HSV mask, fixed threshold 100, Otsu threshold 65.*

![Morphology](screenshots/project2/morphological_operations.png)
*`12290.png`, green mask, 5×5 kernel, one iteration.*

![Success](screenshots/project2/six_image_tests/12348_comparison.png)
*Works reasonably, `12348.png`, blue range: most of the shark body is selected, but the top fin is largely missed.*

![Failure](screenshots/project2/six_image_tests/912_img__comparison.png)
*Failure, `912_img_.png`, blue range: the water is selected instead of the fish, and the outer box covers the whole frame.*

Other tests (blue range, 5×5 opening then closing, boxes for contour area above 20):

| | |
|---|---|
| ![](screenshots/project2/six_image_tests/12290_comparison.png) | ![](screenshots/project2/six_image_tests/12324_comparison.png) |
| ![](screenshots/project2/six_image_tests/911_img__comparison.png) | ![](screenshots/project2/six_image_tests/913_img__comparison.png) |

![Contours](screenshots/project2/contour_detection.png)
*Single-image contour and area annotations; small background patches are detected.*

**Thresholding and contours do not recognise objects.** They only select pixels by rules and trace the boundaries of those regions.

## Project 3: Edge & Feature Explorer

Code: [`project3-edge-feature-explorer/`](project3-edge-feature-explorer/)

![Edges](screenshots/project3/edge_detection.png)
*`12290.png`: Sobel (ksize=3), Laplacian, Canny 100/200.*

![Blur](screenshots/project3/blur_comparison.png)
*`12290.png`: Canny 100/200 without and with a 5×5 Gaussian blur.*

![Pyramid](screenshots/project3/image_pyramid.png)
*`12290.png`: pyramid levels from 1280×720 to 160×90.*

![Rotation](screenshots/project3/rotation_comparison.png)
*`12290.png`: Canny 100/200 after 90° rotation.*

![Blur helps](screenshots/project3/six_image_tests/913_img__comparison.png)
*Blur helps, `913_img_.png`: stripe and gravel edges are reduced.*

![Blur hurts](screenshots/project3/six_image_tests/912_img__comparison.png)
*Blur hurts, `912_img_.png`: the top fin outline disappears.*

![Failure](screenshots/project3/six_image_tests/12348_comparison.png)
*Failure, `12348.png`: much of the low-contrast shark outline is missing.*

| | |
|---|---|
| ![](screenshots/project3/six_image_tests/12290_comparison.png) | ![](screenshots/project3/six_image_tests/12324_comparison.png) |
| ![](screenshots/project3/six_image_tests/911_img__comparison.png) | |

**An edge or keypoint is a visual cue, not a label.** It does not say what the object is.

## Experiment questions

### 1. How does OpenCV represent a colour image?
As a NumPy array of rows × columns × channels, with channels in BGR order. `shape` gives (height, width, channels), and `dtype` gives the number type, here usually `uint8` (0–255). If BGR is shown as RGB, red and blue swap, so an orange fish looks blue and blue water looks orange or brown.

### 2. What did cropping, resizing, rotating and flipping do?
Cropping kept only the central region. Resizing to 50% halved each dimension, leaving a quarter of the pixels. Rotating by 90° swapped width and height, and flipping mirrored the image. Interpolation decides how new pixel values are calculated: nearest-neighbour can look blocky, linear and cubic are smoother, and area averaging suits shrinking. I only tested `INTER_AREA`; the comparison with other methods comes from the learning resources.

### 3. Compare three filters.
On `12290.png` and `913_img_.png`: Gaussian blur smoothed evenly but softened edges. Median blur removed small specks but smeared thin stripes. Bilateral filtering smoothed flat areas while keeping strong edges better, though fine texture still weakened. The differences were subtle at full-image size.

### 4. What happened with kernel size and contrast?
A larger blur kernel averages a wider neighbourhood, so it removes more detail. A 3×3 kernel generally smooths less than 5×5 or 15×15; the verified comparison uses 5×5. CLAHE made the dark reef in `12290.png` easier to see. Global histogram equalization made it worse, with banding and washed-out sharks.

### 5. What did grayscale, HSV and histograms help inspect?
Grayscale shows brightness structure but discards colour. HSV separates colour from brightness, which helps with colour selection, but hue is unreliable in very dark or grey areas. A histogram shows how pixel intensities are spread, but not where those pixels are.

### 6. HSV range versus grayscale threshold
On `12290.png`, Otsu (65) captured more of the sharks than fixed 100, but also more bright sand and rock. Grayscale thresholding struggled because sharks and sand have similar brightness, and shadowed parts were lost. The green HSV mask picked up only small patches, since little of that dark image falls in the range. In other images, the blue range failed where the water was the same colour as the target range.

### 7. What did morphology change?
On the green mask of `12290.png`, erosion removed almost everything, opening removed small specks, dilation enlarged the patches and closing changed little. Erosion and opening can therefore remove parts of a target. In the blue-range test on `12290.png`, one cleaned region included both shark and non-shark pixels.

### 8. What do contours represent?
A contour is the boundary of a region in a binary mask. Area and bounding box measure that region's size and position in pixels. They cannot say what the object is, its real size, or whether the mask is correct. With `RETR_EXTERNAL`, inner holes are not reported.

### 9. Sobel/Laplacian versus Canny
Sobel showed both strong and faint boundaries, including the shark outlines and reef texture. Laplacian was faint on dark images and grainy on textured ones. Canny gave thin, clear edges but missed weak boundaries, such as much of the shark in `12348.png`.

### 10. How did blur, thresholds and scale change results?
Blur reduced texture edges, which helped on `913_img_.png` but removed the fin outline in `912_img_.png`. Lower Canny thresholds generally retain more weak edges and noise, while higher thresholds are more selective. The verified six-image comparison used 100/200; the adjustable threshold GUI has not yet been verified. At smaller pyramid levels, fine details such as gill slits and reef texture become hard to see.

### 11. Most surprising result
The blue HSV range on `912_img_.png`. The aim was to isolate a region by colour, but the range selected the whole water background and left the orange fish as a hole.

### 12. One failure from each project
**Project 1 — `12290.png`:** Histogram equalization caused banding and washed-out regions due to excessive contrast enhancement. Next, test CLAHE with a lower clip limit.

**Project 2 — `912_img_.png`:** The blue HSV range selected the water instead of the orange fish. Next, test an orange HSV range of `[5, 80, 80]` to `[25, 255, 255]`.

**Project 3 — `12348.png`:** Canny missed the shark's outline due to low contrast. Next, reduce the Canny thresholds or apply CLAHE before edge detection.

### 13. Visual judgments versus measurements
Whether a filter "looks better" or a mask "works" is my visual judgment. Image dimensions, threshold values, contour areas and bounding boxes are measurements. They do not prove accuracy, object identity or real-world size, because I did not compare with labelled ground truth.

### 14. What are pyramids and keypoints for?
Pyramids represent an image at several scales, so a system can find structures that appear large or small. Keypoints, such as those from ORB, are distinctive points that can be matched between two views. I answered the keypoint part from the learning resources and did not implement it.

### 15. One thing I understand well, and one that is still confusing
BGR versus RGB and binary mask generation are clear to me. I would like to better understand how to choose HSV ranges and Canny thresholds under changing underwater lighting.
