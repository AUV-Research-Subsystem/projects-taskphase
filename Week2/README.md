# Week 2: OpenCV Image Lab (Route B report)

Three notebooks that explore underwater photos with OpenCV.

- [Project 1: Pixel & Filter Studio](project1-pixel-filter-studio/Project1_Pixel_Filter_Studio.ipynb)
- [Project 2: Color & Shape Detective](project2-color-shape-detective/Project2_Color_Shape_Detective.ipynb)
- [Project 3: Edge & Feature Explorer](project3-edge-feature-explorer/Project3_Edge_Feature_Explorer.ipynb)
- [Extra Questions](extra_experiments.py)

**Dataset:** UIEB, the Underwater Image Enhancement Benchmark ([official page](https://li-chongyi.github.io/proj_benchmark.html), academic use only). The 16 sample photos were taken from a [GitHub copy](https://github.com/JJsnowx/UIEB_Dataset) and resized so the longest side is at most 800 px. Original filenames are in [image_list.csv](image_list.csv). The full dataset is not committed.

All three projects share the 16-image sample. The batch tests use six of them: photo1, photo10, photo11, photo12, photo13 and photo14. Main single-image results use `photo1.jpg` (800×500).

## Project 1: Pixel & Filter Studio

![BGR vs RGB](screenshots/p1_bgr_vs_rgb.png)
*photo1. Left: BGR shown as RGB. Right: converted correctly.*

![Geometry](screenshots/p1_geometry.png)
*photo1. Centre crop, 50% resize, 90° clockwise rotation, horizontal flip.*

![Blur filters](screenshots/p1_blur.png)
*photo1. Gaussian k=9, median k=9, bilateral d=9 (sigma 75).*

![Filter zoom](screenshots/x_filters_zoom.png)
*photo1 zoomed. Left to right: original, Gaussian, median, bilateral.*

![Contrast](screenshots/p1_contrast.png)
*photo1. Grayscale, equalizeHist, CLAHE (clip 2.0, 8×8 tiles).*

![Histogram](screenshots/p1_histogram.png)
*photo1 gray levels before and after CLAHE.*

![Brightness and sharpening](screenshots/p1_bright_sharp.png)
*photo1. Failure case: alpha=1.5, beta=30 washes out bright areas. Also shows 3×3 sharpening.*

![Green haze](screenshots/p1_test_photo11.png)
*photo11. Original, Gaussian k=9, CLAHE. CLAHE makes the hazy structure easier to see.*

Other test images: [photo1](screenshots/p1_test_photo1.png), [photo10](screenshots/p1_test_photo10.png), [photo12](screenshots/p1_test_photo12.png), [photo13](screenshots/p1_test_photo13.png), [photo14](screenshots/p1_test_photo14.png).

## Project 2: Color & Shape Detective

Settings: HSV LOWER=(90,50,50), UPPER=(130,255,255) (blue), kernel 5×5, open then close, minimum area 300 px.

**Hue** is which color it is, **saturation** is how vivid it is, and **value** is how bright it is.

![HSV channels](screenshots/p2_hsv_channels.png)
*photo1 hue, saturation and value channels.*

![HSV mask](screenshots/p2_hsv_mask.png)
*photo1. Original, mask, green overlay, selected pixels (70.9% selected).*

![Thresholds](screenshots/p2_threshold_comparison.png)
*photo1. HSV mask, fixed (127), Otsu (122), adaptive (block 31, C=5).*

![Morphology](screenshots/p2_morphology.png)
*photo1. Original mask, erosion, dilation, opening, closing (5×5).*

![Contours](screenshots/p2_contours.png)
*photo1. Works reasonably: the blue water is separated from the statue. 2 contours kept.*

![Failure haze](screenshots/p2_test_photo11.png)
*photo11. Failure: green haze is outside the blue hue range, so 0 contours.*

![Failure fish](screenshots/p2_test_photo10.png)
*photo10. Failure: blue-toned background is selected. The yellow fish is not targeted.*

Other test images: [photo1](screenshots/p2_test_photo1.png), [photo12](screenshots/p2_test_photo12.png), [photo13](screenshots/p2_test_photo13.png), [photo14](screenshots/p2_test_photo14.png).

This tool finds colors and regions. It does **not** recognise what an object is.

## Project 3: Edge & Feature Explorer

![Gradients](screenshots/p3_gradients.png)
*photo1. Gray, Sobel x, Sobel y, Sobel magnitude, Laplacian (3×3 Sobel).*

![Sobel vs Canny](screenshots/p3_sobel_vs_canny.png)
*photo1. Gray, Sobel, Canny 80/160.*

![Canny thresholds](screenshots/p3_canny_thresholds.png)
*photo1. Canny 30/90, 80/160, 150/250.*

![Blur before Canny](screenshots/p3_blur_before_canny.png)
*photo1. No blur, Gaussian 5, Gaussian 9, all Canny 80/160.*

![Useful blur](screenshots/p3_test_photo14.png)
*photo14. Blur 5 removes much of the sand texture and keeps most of the ray's spots.*

![Failure blur](screenshots/p3_test_photo10.png)
*photo10. Failure: blur 5 erases the stripes on the yellow fish.*

![Failure haze](screenshots/p3_test_photo11.png)
*photo11. Failure: almost no edges at 80/160, and none visible after blur.*

![Pyramid](screenshots/p3_pyramid.png)
*photo1 pyramid levels.*

![Scale](screenshots/p3_scale_edges.png)
*Canny at 2×, 1×, 0.5× and pyramid level 2.*

![Rotation](screenshots/p3_rotation.png)
*Canny before and after a 30° rotation.*

![ORB](screenshots/p3_orb.png)
*ORB keypoints on the original and rotated image.*

Other test images: [photo1](screenshots/p3_test_photo1.png), [photo12](screenshots/p3_test_photo12.png), [photo13](screenshots/p3_test_photo13.png).

Edges and keypoints are visual cues. They do not say what an object is.

## Questions

**1. How is a color image represented?**
As a NumPy array of rows × columns × 3 channels, in BGR order. shape for photo1 is (500, 800, 3): height, width, channels. dtype is uint8, so each value is 0 to 255. If BGR is shown as RGB, red and blue swap, and the blue water looks orange.

**2. What did crop, resize, rotate and flip do?**
Cropping kept only the centre. Resizing to 50% reduced the pixel count. Rotating swapped width and height, and flipping mirrored the image. When enlarging 6×, nearest-neighbour looks blocky, while linear and cubic look smoother. None of them brings back missing detail.

![Interpolation](screenshots/x_interpolation.png)

**3. Comparing three filters (photo1, size 9).**
Gaussian softened everything, including edges. Median gave a patchy, painted look and removed small dots. Both lost the thin spines of the sea urchin. Bilateral kept edges and spines best while smoothing flatter areas, but still lost some fine texture. This photo has little visible noise, so this mainly compares what each filter damages.

**4. Kernel size and contrast.**
Gaussian k=3 changed little. k=25 blurred away the texture. CLAHE with clip 2.0 improved local contrast, while alpha=1.5 with beta=30 washed out bright areas.

![Kernel size](screenshots/x_kernel_size.png)

**5. Grayscale, HSV and histogram.**
Grayscale shows brightness and structure but drops color. HSV separates color from brightness, though hue is unreliable in gray or very dark pixels. A histogram shows how brightness values are spread but not where they are in the image.

**6. HSV range vs grayscale threshold.**
On photo1 the HSV mask separated blue water from the statue. Fixed and Otsu split by brightness, picking out light stone instead. Adaptive kept local texture and outlines, so it was noisy. HSV struggled with green water (photo11) and blue-tinted background (photo10). Grayscale cannot tell two colors of equal brightness apart. The threshold comparison was run on photo1 only.

**7. What did morphology change?**
Erosion shrinks white regions and dilation grows them. Opening removes specks and closing fills small holes. Open then close at k=5 cut the outer contours from 257 to 9 (white area 70.9% to 69.7%). At k=15 there were 2 contours and 65.8% white, with blocky edges and lost detail.

![Morphology kernel](screenshots/x_morph_kernel.png)

**8. What do contours represent?**
The outlines of white regions in a mask. Area and bounding box measure size in pixels and extent. On photo1 the largest region was 281,528 px with a box of 800×500, which is mostly water. Neither tells what the region is or its real-world size.

**9. Sobel/Laplacian vs Canny.**
Sobel gives edge strength, so strong and weak boundaries differ in brightness. Laplacian looked fainter and speckled here. Canny gives thin on/off edges. It is cleaner to read but drops boundaries below the thresholds.

**10. Blur, thresholds and scale.**
At Canny 80/160, edge pixels fell from 68,926 (no blur) to 26,732 (blur 5) and 7,677 (blur 9). Low thresholds added texture, and high thresholds broke boundaries. Smaller scales merged fine texture into coarser shapes. The fish stripes in photo10 disappeared with blur 5.

**11. Most surprising result.**
photo11 looks as if it has a visible structure, yet the blue HSV mask found nothing and Canny 80/160 found almost no edges. CLAHE on grayscale made the structure much clearer.

**12. One failure per project.**

| Project | What went wrong | Likely reason | Test next |
|---|---|---|---|
| 1 (photo1) | Bright areas washed out | Values clipped at 255 | Lower alpha and beta |
| 2 (photo11) | Nothing selected | Green hue outside 90–130 | A range around the measured green hue |
| 3 (photo11) | Almost no edges | Low contrast from haze | CLAHE before Canny |

**13. Visual judgments vs measurements.**
"Sharper", "cleaner" and "worked well" are visual judgments. Shape, edge-pixel counts, mask percentage, contour area and match counts are measurements. They do not prove that an edge is a true boundary or that an object was found.

**14. Pyramids and keypoints.**
A pyramid holds smaller copies of an image so features of different sizes can be found. Keypoints are distinctive spots that can be matched between views. After a 30° rotation, ORB (500 keypoints per view) gave 274 cross-checked matches, of which 260 landed within 5 px of the expected position.

**15. Understood well / still confusing.**
Still need to work to completely be perfect with the concept.
