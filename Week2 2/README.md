# Week 2 · OpenCV Image Lab: from pixels to features

**Presentation route: B (documented README).** This file is the full report: every figure below has the image filename and the exact settings in its title, so nothing needs to be run. The three tools are also wired into one Streamlit app (`app.py`, five tabs: the three projects, a failure gallery, and these Experiment Notes). It can be deployed for Route A later without any code changes.

| Folder / file | What it is |
|---|---|
| `project1-pixel-filter-studio/` | `ops.py` (image info, crop/resize/rotate/flip, channels, histogram, brightness/contrast, box/Gaussian/median/bilateral, sharpen, equalisation, CLAHE) + `app.py` (Streamlit UI) |
| `project2-color-shape-detective/` | `ops.py` (HSV range with hue wrap, fixed/Otsu/adaptive threshold, morphology, contours + measurements, overlay) + `app.py` |
| `project3-edge-feature-explorer/` | `ops.py` (pre-blur, Sobel, Laplacian, Canny, auto-Canny, pyramids, rotate/perspective, ORB + RANSAC check) + `app.py` |
| `app.py`, `shared.py` | One app with all three tools as tabs, plus the shared image picker/download helpers |
| `experiments/run_experiments.py` | Produces every figure in `screenshots/` and every number in `experiments/results.csv` |
| `experiments/results.csv` | 79 rows: project, image, operation, settings, measurements |
| `images/` | The fixed 16-image sample (see Data) |

## Data

- **Dataset:** UIEB (Underwater Image Enhancement Benchmark), *raw-890* set. Kaggle page: <https://www.kaggle.com/datasets/larjeck/uieb-dataset-raw>. To get the full set, sign in to Kaggle and use **Download**, or run `kaggle datasets download -d larjeck/uieb-dataset-raw`. The full dataset is **not** committed.
- **Sample:** 16 images, picked by eye from a contact sheet of 49 images (every 18th file). I picked them to spread across colour cast (deep blue, cyan, green, yellow-green), brightness (dark 162/270 to bright 666), texture (flat water to dense coral 414) and subject (fish, divers, wreck, urchin, coral). The filenames follow the `UIEB_<n>.png` numbering of the copy I downloaded (a GitHub mirror of raw-890 with renamed files), so they won't match the original UIEB filenames one-to-one. Images wider than 800 px were shrunk to 800 px on the long side with `INTER_AREA` to keep the repo small. All shapes quoted below are for these stored copies.

![The shared 16-image sample](screenshots/00_sample_16_images.png)

| Image | Why it is in the sample |
|---|---|
| UIEB_0 | strong blue cast, fish over rocky reef |
| UIEB_18 | dugong over seagrass, sand + green |
| UIEB_36 | pink coral, low saturation, fine texture |
| UIEB_162 | dark scene, diver in black wetsuit |
| UIEB_180 | very hazy, almost no contrast, light rays |
| UIEB_252 | small (287×176) wreck, strong straight lines |
| UIEB_270 | dark water, orange suit, lit reef |
| UIEB_306 | deep blue, red channel ~0, sunfish |
| UIEB_378 | divers with yellow fins, bright surface |
| UIEB_396 | yellow fish, purple coral |
| UIEB_414 | dense table-coral texture, cyan-green |
| UIEB_504 | murky green, low contrast |
| UIEB_594 | orange sea fan, black fish |
| UIEB_612 | black urchin with thin spines on a wreck |
| UIEB_666 | bright, yellow coral, sand |
| UIEB_846 | yellow-green murk, yellow object |

---

<!-- notes-start -->

## Project 1 · Pixel & Filter Studio

The tool loads an image and shows width, height, channels, dtype and value range. It converts BGR→RGB before display. You can crop (x/y range sliders), resize with a choice of interpolation, rotate (keep size or grow the canvas) and flip. Then you apply one operation from: brightness/contrast, box/Gaussian/median blur, bilateral, sharpen, histogram equalisation, or CLAHE. Original and result sit side by side with a download button and a reset button. There's also a channel/histogram viewer (BGR, HSV, grayscale).

**1. Inspect: image info, BGR vs RGB, channels, histogram** (UIEB_306, no processing)

![P1 inspect](screenshots/p1_01_inspect_channels.png)

**2. Geometry and interpolation** (UIEB_252 crop x60:140 y50:110 upscaled ×6; rotate 30°; flip; UIEB_414 shrunk to 25%)

![P1 geometry](screenshots/p1_02_geometry_interpolation.png)

**3. Comparison: four filters + sharpen on the same photo** (UIEB_36, k=7, bilateral d=9 σc=σs=75)

![P1 filters](screenshots/p1_03_filter_comparison.png)

**4. One parameter at a time: median kernel size and CLAHE clip limit** (UIEB_414, UIEB_180)

![P1 sweeps](screenshots/p1_04_kernel_and_contrast_sweeps.png)

**5. Failure cases** (UIEB_306 global equalisation; UIEB_504 α=2.2 β=−60 and sharpen amount 2)

![P1 failures](screenshots/p1_05_failure_cases.png)

*Caption:* global `equalizeHist` on UIEB_306 raised RMS contrast from 11.2 to 70.3. But it did that by stretching a narrow band of blue values, so the smooth water turned into visible bands and the JPEG blocks of the original video frame became obvious. Contrast α=2.2 on UIEB_504 pushed 17.5% of pixels to 0 or 255 (was 0%), so that detail is gone. Sharpen ×2 raised Laplacian variance from 66 to 3,799, but most of that new "detail" is amplified sensor noise and compression.

**6. Same setting on 8 images** (CLAHE clip=2, tile=8)

![P1 CLAHE on 8 images](screenshots/p1_06_clahe_on_eight_images.png)

CLAHE raised RMS contrast on all eight: most on the flattest images (UIEB_504 22.8→35.9, UIEB_180 18.5→24.2) and least on images that already had contrast (UIEB_666 42.5→46.2). It only works on lightness (the L channel of LAB). So it cannot bring back a red channel that the water absorbed: UIEB_306 has 98.7% of pixels with red < 20.

## Project 2 · Color & Shape Detective

The tool converts to HSV and has hue low/high sliders (low > high wraps through red), plus saturation and value ranges and six presets. Alternatively you can pick a grayscale fixed/Otsu/adaptive threshold (with invert and pre-blur). Then you apply erosion/dilation/opening/closing with a chosen kernel size, shape and iteration count. It draws outer contours above a minimum area and shows original, mask and overlay side by side, with a table of area, bounding box, perimeter, circularity and extent per contour.

> **Thresholding and contours do not recognise what an object is.** They group pixels by colour or brightness and trace the outline of each group.

**1. Main input/output** (UIEB_594, HSV H5–25 S120–255 V90–255, open k=5 then close k=9, ellipse, min area 300)

![P2 main](screenshots/p2_01_hsv_mask_contours.png)

This one works reasonably. The sea fan becomes one contour of 66,832 px² (box 406×254). The black fish in front of it cut holes in the mask, but those holes are inside the outer contour, so the area counts them as sea fan.

**2. Comparison: HSV range vs Otsu vs adaptive on the same images** (UIEB_666, UIEB_612)

![P2 HSV vs grayscale](screenshots/p2_02_hsv_vs_gray_threshold.png)

**3. Morphology on one mask** (UIEB_666, HSV H10–35 S120+ V90+, ellipse kernels)

![P2 morphology](screenshots/p2_03_morphology.png)

**4. Failure cases** (UIEB_846 similar colours; UIEB_162 dark lighting)

![P2 failures](screenshots/p2_04_failure_cases.png)

*Caption (top):* the yellow object in UIEB_846 has the same hue as the yellow-green murk around it. The HSV mask (H15–35) covers 35.2% of the frame, and the largest contour (64,217 px²) is the object merged with the water to its right. Otsu (T=146) does no better (37.9%) because the water is as bright as the object. *Caption (bottom):* in UIEB_162 a "dark" range (V ≤ 60) catches the wetsuit, the shadowed reef and the dark water together. After a close k=7 it all becomes one 150,574 px² region that covers 42% of the image.

**5. Eight images, colour range vs Otsu**

![P2 eight images](screenshots/p2_05_eight_images.png)

Two of these surprised me. In UIEB_0, the "deep blue" range selected 99% of the image, because the water, rocks and fish are all tinted the same blue. In UIEB_18, the "green" range caught the seagrass *and* the dugong's back, which the water tints green.

## Project 3 · Edge & Feature Explorer

The tool shows the (optionally transformed) image, the blurred grayscale and two edge methods side by side. Methods: Canny, auto-Canny (thresholds at median ± 33%), thresholded Sobel magnitude, thresholded Laplacian, and raw Sobel/Laplacian. The view can be rotated, perspective-tilted or taken from a Gaussian-pyramid level. Blur type and kernel are adjustable. An optional panel matches ORB keypoints between the original and a rotated/scaled copy, and reports how many matches survive a RANSAC homography check.

> **An edge or keypoint is a visual cue, not a semantic label.** It marks where brightness changes or a patch is distinctive; it does not say what the patch belongs to.

**1. Main: Sobel x/y, Sobel magnitude, Laplacian, Canny** (UIEB_252, Gaussian k=3 first)

![P3 main](screenshots/p3_01_sobel_laplacian_canny.png)

**2. Comparison of methods on two more images** (UIEB_0, UIEB_378; Gaussian k=5; Sobel/Laplacian threshold 70; Canny 40/120)

![P3 methods](screenshots/p3_02_method_comparison.png)

**3. Blur helps and blur hurts** (Gaussian k=1/5/9 then Canny 50/150; UIEB_414 full frame, UIEB_612 zoom y150:450 x300:600)

![P3 blur](screenshots/p3_03_blur_helps_and_hurts.png)

**4. Canny thresholds** (UIEB_0, Gaussian k=5)

![P3 thresholds](screenshots/p3_04_canny_thresholds.png)

**5. Scale: Gaussian pyramid** (UIEB_378, same Gaussian k=3 + Canny 50/150 at each level)

![P3 pyramid](screenshots/p3_05_pyramid_scale.png)

**6. Optional stretch: ORB matching across views** (UIEB_666, nfeatures=1000, ratio test 0.75, RANSAC 5 px)

![P3 ORB](screenshots/p3_06_orb_matching.png)

**7. Fixed vs automatic Canny thresholds on 8 images**

![P3 eight images](screenshots/p3_07_eight_images.png)

**8. Failure case + one tested fix** (UIEB_306, UIEB_180)

![P3 failure](screenshots/p3_08_failure_low_contrast.png)

*Caption:* UIEB_306 has a grayscale standard deviation of only 10.7. Gaussian k=5 + Canny 50/150 marks 0.4% of pixels and does not trace the sunfish at all; only the small striped fish and the watermark show up. CLAHE (clip 2.5) on its own barely helped (0.7%). CLAHE *plus* lower thresholds (20/60) recovered the body and fin outline, but it also brought in lots of reef texture at the bottom (4.1%). UIEB_180 behaves the same way: 0.05% → 7.9%.

---

## Answers to the questions

### 1. How does OpenCV represent a colour image, and what do shape and dtype tell you?

OpenCV loads a colour image as a NumPy array with three dimensions: rows, then columns, then channels. For UIEB_306 the shape is (450, 800, 3), which means the image is 450 pixels tall, 800 pixels wide and has three colour values for every pixel. The dtype is uint8, so each of those values is a whole number between 0 and 255. The part that caught me out at first is the channel order. OpenCV stores the channels as blue, green, red, while matplotlib and most other display tools expect red, green, blue. When I passed the array straight to matplotlib without converting it, the red and blue channels swapped places, and the deep blue water in UIEB_306 came out a muddy orange-brown with a golden-looking sunfish (figure P1-1). Shape is the quickest way to check the size of an image and whether it is colour or grayscale, since a grayscale image only has two numbers in its shape. Dtype tells you the range of values and how arithmetic will behave. With uint8, adding 200 and 100 in plain NumPy wraps around to 44, whereas cv2.add clips the result at 255, so the same sum can give two very different images depending on which function you use.

### 2. What did cropping, resizing, rotating or flipping do, and how can interpolation change fine detail?

Cropping turned out to be ordinary array slicing, written as img[y0:y1, x0:x1] with the rows first. I added .copy() after the slice, because without it the crop shares memory with the original and drawing on one changes the other. Flipping simply reorders the pixels, so nothing is lost and flipping twice gives back the exact original. Rotating by 30 degrees on the same canvas size cut off the corners of UIEB_252 and filled the empty areas with black, and growing the canvas kept the corners but added black triangles around the edges (figure P1-2). Interpolation mattered most when I enlarged a small crop of UIEB_252 six times. Nearest-neighbour copied each pixel into a block, so the result looked like large square tiles. Linear and cubic interpolation blended neighbouring pixels and gave smooth edges that were also quite blurry. None of the three methods could add detail that was missing from the original pixels, because all they do is estimate values between pixels that already exist. Shrinking showed the same idea in the other direction. When I reduced UIEB_414 to a quarter of its size with nearest-neighbour, it skipped most pixels and the coral texture turned speckled and jagged, while INTER_AREA averaged groups of pixels and gave a clean, smooth result.

### 3. Compare at least three filters on the same photo.

I ran a box blur, a Gaussian blur and a median blur, all with a kernel size of 7, plus a bilateral filter (d=9, sigma colour and sigma space both 75) and a sharpening kernel, on UIEB_36 (figure P1-3). To put a number on how much fine detail survived, I used the variance of the Laplacian, which was 559 for the original photo. The box blur dropped it to 5.5 and the Gaussian blur to 10.2. Both removed noise well, and both also smeared the fine coral texture and left soft halos around the edge of the pink coral. The median blur kept a slightly crisper outline (18.1), but it turned the small polyp texture into flat patches that looked painted on. The bilateral filter kept the most detail of the smoothing filters (87.3, about 16 percent of the original). It preserved the edge of the coral well because it only averages neighbouring pixels that have a similar colour, although the surrounding reef still became smooth and a little cartoon-like. Sharpening went the opposite way and raised the score to 13,946, about 25 times the original, but most of that increase came from boosting noise and compression blocks along with the real texture. Overall, the box and Gaussian blurs reduced noise the most, the bilateral filter did the best job of keeping edges, and every smoothing filter cost some fine texture.

### 4. What happened when you changed a kernel size or contrast setting?

I changed one setting at a time on two images (figure P1-4). With a median blur on UIEB_414, a kernel of 3 removed a little speckle and the coral plates still looked like coral, with a Laplacian variance of 219. At a kernel of 9 the plate texture was smeared away (17), and at 21 the coral turned into soft blobs (3). The kernel size of 3 was the useful setting in this case. For contrast I tried CLAHE on the hazy UIEB_180. A clip limit of 2.5 raised the RMS contrast from 18.5 to 25.6 and made the reef readable through the haze, which I consider a useful result. Raising the clip limit to 12 pushed the contrast up to 43.3, but the water filled with grainy noise and the light rays became harsh, so that setting made the image worse. Global histogram equalisation on UIEB_306 was another setting that made things worse, because it produced visible bands across the smooth blue water (figure P1-5).

### 5. What did grayscale, HSV and a histogram help you inspect, and what does each hide?

The histogram of UIEB_306 summed up the main problem with underwater colour in a single plot. Almost all of the red values sit between 0 and 20, while the blue values cluster around 130 to 160, which shows how much red light the water absorbed. HSV helped by separating which colour a pixel is (hue) from how strong and how bright it is (saturation and value). The hue channel of UIEB_306 was nearly one flat value across the whole frame, which explained why no hue range could separate the sunfish from the water around it. Grayscale is what the edge detectors work on, and it was useful for seeing brightness structure without colour getting in the way. Each of these views also hides something. Grayscale throws colour away, so the yellow object in UIEB_846 almost disappears against green water of a similar brightness. A histogram keeps the counts of each value and loses where those pixels are in the image, so two very different photos can share the same histogram. Hue becomes unreliable when saturation is low, because greyish pixels can end up with almost any hue value.

### 6. In Project 2, how did HSV range thresholding compare with the grayscale threshold, and what made each struggle?

The HSV range worked well whenever the target had a colour that the water did not share. It picked out the orange sea fan in UIEB_594, the yellow coral in UIEB_666, and the black urchin in UIEB_612 when I limited value to 45 or below (figures P2-2 and P2-5). It struggled when the water had the same tint as the target. In UIEB_846 the yellow object sat in yellow-green murk, in UIEB_0 the blue range covered 99 percent of the image because the water, rocks and fish were all the same blue, and in UIEB_18 the green range picked up the dugong's back along with the seagrass. It also struggled in dark scenes such as UIEB_162, where every dark region looks alike. Otsu thresholding only separates bright pixels from dark ones, so it had trouble whenever the background was as bright as the target. On UIEB_666 it selected the bright sand together with the coral (31.8 percent of the image, compared with 15.1 percent for the HSV range), and on UIEB_612 it selected the shadowed half of the wreck together with the urchin (47.1 percent compared with 6.7 percent). Adaptive thresholding reacts to local changes in brightness, so on busy reef it outlined almost everything and covered 81.9 percent of UIEB_666.

### 7. What changed when you applied morphology to a mask?

I tested each operation on the coral mask from UIEB_666 (figure P2-3). The raw mask had 5 contours and a lot of small holes. Erosion with a kernel of 7 shrank the mask from 15.6 to 11.7 percent coverage and widened the holes, so it removed part of the target. Dilation with the same kernel filled the holes and grew the outline to 18.3 percent, and some of that growth spread onto the rubble underneath the coral. Opening removed small specks but also cut thin connections between parts of the mask, which raised the contour count to 6. Closing with a kernel of 7 filled the holes and merged everything into a single contour, which was the cleanest result. When I raised the closing kernel to 31, the coral turned into a smooth rounded blob that spilled into the rock below it, so it joined regions that did not belong together. The same thing happened on UIEB_162, where a closing kernel of only 7 joined the diver's wetsuit to the dark shadows around it. From these tests I found that the size of the kernel had a bigger effect than the choice of operation.

### 8. What do contours represent, and what can contour area or a bounding box measure?

A contour is the list of points along the boundary of one connected white region in a binary mask. From that outline I could measure the area in pixels, the bounding box, the perimeter, the circularity and the extent, which is how much of its bounding box the region fills. All of these describe the shape of that region in this particular image. They cannot say what the region is, because a contour of orange pixels could be a sea fan, a diving suit or a patch of lit reef. They also cannot give a real-world size in centimetres, since that would require knowing the distance to the camera and the camera's calibration. A single contour might really be two touching objects, or one object split in two by something in front of it, like the black fish swimming in front of the sea fan in UIEB_594. Because I used outer contours only, the area also counts any holes inside the outline as part of the region.

### 9. In Project 3, how did Sobel and Laplacian compare with Canny?

Sobel in the x and y directions shows which way an edge runs. On UIEB_252, Sobel x lit up the near-vertical planks of the wreck and Sobel y picked out the long diagonal lines of the hull (figure P3-1). When I thresholded the Sobel magnitude, the edges came out thick and doubled, and a lot of surface texture was included, with 16.1 percent of pixels marked as edges. The Laplacian, which is a second derivative, responded strongly to noise and fine speckle and drew lines on both sides of thin features. Canny produced thin, connected lines one pixel wide, marked 6.7 percent of the pixels, and followed the outline of the hull well. Its weakness was that a fixed threshold dropped weaker boundaries. On UIEB_0 with thresholds of 40 and 120, Canny kept the line of the barracuda's back but lost most of the rock outlines that Sobel had shown (figure P3-2).

### 10. How did blur, edge thresholds and image scale change the result?

Blurring before running Canny had a large effect (figure P3-3). On the dense coral in UIEB_414, the share of edge pixels fell from 21.4 percent with no blur to 4.2 percent with a Gaussian kernel of 5 and 0.5 percent with a kernel of 9. The kernel of 5 helped, because it removed the small polyp clutter and left the outlines of the coral plates. On the zoomed urchin in UIEB_612, the thin spines showed up as streaks with no blur (6.2 percent), but with a kernel of 5 only the outer rim of the urchin remained (1.2 percent). The spines disappeared completely, and that was the useful detail lost to blurring. Changing the Canny thresholds on UIEB_0 gave a similar range (figure P3-4). With 10 and 30, every rock was outlined (16.1 percent), with 50 and 150 only a few lines remained (1.0 percent), and with 120 and 250 almost nothing was left (0.1 percent). For scale, I ran the same settings on four levels of a Gaussian pyramid of UIEB_378 (figure P3-5). The smaller levels lost the fine texture on the wreck and the details of the divers' equipment and kept the outlines of their bodies. The edge density rose from 6.4 to 13.8 percent as the image got smaller, because each edge pixel covers a larger share of a smaller image.

### 11. Which project result was most surprising?

The result that surprised me most came from Project 2. When I applied a deep blue hue range (95 to 125) to UIEB_0, it selected 99 percent of the image (figure P2-5). I had expected HSV to make finding colours easy, but in that photo the water tints the fish, the rocks and the water itself the same shade of blue, so they all fall inside one hue range. The yellow fins in UIEB_378 surprised me for a related reason. They look clearly yellow to the eye, which I expected to land around hue 30, yet when I measured the actual pixels the median was hue 41, with saturation 139 and value 218. My first range missed the fins almost entirely, and the range of 25 to 50 for hue, with saturation above 80 and value above 150, only caught them after I measured the pixels first. This taught me that a colour that looks obvious can still sit somewhere unexpected in the numbers, so I should check the pixel values before choosing a range.

### 12. One failure from each project

In Project 1, global histogram equalisation on the Y channel of UIEB_306 turned the smooth water into visible bands and blocky patches, even though the RMS contrast rose from 11.2 to 70.3 (figure P1-5). The likely reason is that the image used only a narrow band of brightness values, and stretching that band across the full 0 to 255 range also stretched the small steps left by video compression until they became visible. The next thing I would test is CLAHE with a clip limit of 2 or lower, and I did try this in the same figure, where it gave a much cleaner result. Running a denoising filter before equalising would be another option to try.

In Project 2, an HSV range of hue 15 to 35, saturation above 120 and value above 90, followed by an opening with a kernel of 5, merged the yellow object in UIEB_846 with the yellow-green water beside it into one contour of 64,217 square pixels (figure P2-4). The likely reason is that the object and the water share both their hue and their brightness. Next I would try tighter saturation and value limits, or the a and b channels of the LAB colour space, and I suspect colour alone may simply not be enough to separate them in this photo.

In Project 3, a Gaussian blur of 5 followed by Canny with thresholds of 50 and 150 missed the outline of the sunfish in UIEB_306 entirely and marked only 0.4 percent of pixels as edges (figure P3-8). The likely reason is that the grayscale standard deviation of this image is only 10.7, so the brightness gradients never become strong enough to pass a threshold of 50. I tested one change already: applying CLAHE first and lowering the thresholds to 20 and 60 recovered the body and fin outline at 4.1 percent edge density, though it also brought in a lot of reef texture at the bottom of the frame. The next step would be to set the thresholds relative to each image's own spread of gradient values.

### 13. Which results are visual judgements, and which are measurements?

The measurements in this lab are the image shape and dtype, the mean of each channel, the Laplacian variance, the RMS contrast, the percentage of clipped pixels, the mask coverage, the contour areas and bounding boxes, the edge density, and the keypoint and match counts. All of them are recorded in experiments/results.csv. The visual judgements are statements such as the coral looking crisper, the mask covering the sea fan, the blur helping, or a result looking worse. These come from me looking at the images. The measurements have clear limits on what they can show. Nearest-neighbour upscaling scored a higher Laplacian variance (90) than cubic interpolation (2.2) only because its blocky steps create sharp jumps between pixels. Sharpening scored 25 times more detail, and most of that was noise. Equalisation raised contrast more than six times while making the image look worse. Mask coverage only tells me how many pixels were selected, and since I had no hand-drawn ground truth masks, I cannot prove the right pixels were chosen. Sixteen images is also a small sample, so none of these numbers can show how the methods would behave on underwater images in general.

### 14. What are image pyramids and keypoints for?

An image pyramid stores the same image at a series of smaller sizes, each one half the width and height of the level above it. Objects appear at different sizes depending on how far they are from the camera, and a filter or search window of a fixed size only suits objects of one particular size. Running the same operation on every level of the pyramid lets a system find a feature at whatever size it appears, and the small levels are cheap enough to search first before refining on the larger ones. In my pyramid experiment on UIEB_378 (figure P3-5), the smaller levels kept only the large outlines, which shows how each level emphasises structure at a different scale. Keypoints such as ORB are small, distinctive patches of an image, each stored with a descriptor so that the same patch can be found again in another view. Systems use them to match frames, track motion, stitch images together and estimate how a camera has moved. On UIEB_666 (figure P3-6), ORB found 543 matches between the original and a copy rotated by 30 degrees, 257 with a perspective-tilted copy, 265 with a half-size copy and 486 with a blurred copy. A RANSAC check agreed with almost all of them (543, 254, 263 and 481). This suggests that ORB handled rotation and blur better than perspective and scale changes in this test, although these were artificial changes to a single photo and real second views of a scene would be harder.

### 15. What is one OpenCV fundamental you understand well now, and one that still feels confusing?

The fundamental I understand well now is that an image is a NumPy array and that almost every operation in OpenCV is arithmetic on that array. A colour photo is a grid of height by width by 3 uint8 numbers between 0 and 255. Once I started thinking of images this way, many topics that had seemed separate began to look like the same idea. Cropping is array slicing, written as img[y0:y1, x0:x1], and because rows come first the y range comes before the x range. Drawing functions such as cv2.rectangle take points as (x, y), which is the opposite order, so it is easy to mix the two up. A mask is a second array of 0s and 255s with the same height and width as the image, and morphology, contours and coverage are all calculations on that array. The difference between BGR and RGB is only the order of the last axis, which is why showing UIEB_306 without converting turned the blue water orange-brown. The uint8 type explains why strong contrast and sharpening clip values, since anything pushed above 255 or below 0 is cut off, and that is exactly what my clipped pixel percentage measures. Filters such as blurs, Sobel and the Laplacian are small grids of weights that slide across the image, and each output pixel is a weighted sum of its neighbours. That explains why a larger kernel blurs more and why the Laplacian amplifies noise. Thinking of images as arrays also changed how I check my work. When a result looks wrong, I now look at the shape, the dtype and the minimum and maximum values before assuming the method itself is at fault.

The part that still confuses me is choosing parameters that work across different images, especially Canny thresholds and morphology kernel sizes. I understand what each parameter does, but I cannot yet predict a good value for a new image. Canny with thresholds of 50 and 150 found almost nothing on the low-contrast UIEB_306, with 0.4 percent edges and a grayscale standard deviation of only 10.7, while on UIEB_0 thresholds of 10 and 30 outlined every rock and marked 16.1 percent of the pixels. The automatic rule of setting the thresholds at the median brightness plus or minus 33 percent did not solve this either, since it dropped to 0.5 percent on UIEB_36 and rose to 8.6 percent on UIEB_270. Morphology behaved in a similar way. A closing with a kernel of 7 neatly joined the coral in UIEB_666 into one contour, a kernel of 31 merged it with the rock below, and on UIEB_162 even a kernel of 7 joined the diver's wetsuit to the shadows. The right kernel size seems to depend on how large the object is in pixels, which changes with its distance from the camera. Otsu thresholding has a related problem, because it assumes the histogram has two peaks, one for the object and one for the background. Underwater scenes often have three or more groups of brightness, such as water, sand, the subject and shadows, so Otsu placed its split in an unhelpful spot on UIEB_666 and selected 31.8 percent of the image compared with 15.1 percent for the HSV range. My understanding is that these methods respond only to contrast and size, and underwater photos vary a great deal in both. What I would like to learn next is how to set parameters relative to each image, for example by scaling the Canny thresholds to the image's own spread of gradient values or choosing a kernel size from the expected size of the object, and at what point it becomes more sensible to use a learned model than to keep tuning these values by hand.

---

### Video frames (overview only)
Not implemented. A video is a sequence of the same kind of arrays: `cv2.VideoCapture(path)` and `cap.read()` return one BGR frame at a time. Every operation above could run per frame, and ORB matching between consecutive frames is how simple motion tracking starts.
