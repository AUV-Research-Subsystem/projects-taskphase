# Experiment Notes

> **Draft status:** explanations come from the OpenCV tutorials; numbers were measured with this app's code on your UIEB sample
> (images resized to max 900 px). Things I measured but did **not** judge by eye are marked *(check visually)*.
> **[FILL IN]** lines need your own observation. Rewrite everything in your own words before submitting.

**Sample used:** 35 UIEB frames in `sample/` (filenames `12324`...`5818`). They differ a lot: near-black night shots with sharks (`12324`, `12348`), green murky water (`15001`, `15003`, `15426`, `15544`), clear blue reef (`2774`-`3015`), pale sandy scenes (`12422`, `3330`), and shots with thin lines (`15113` blue line, `3650`/`5818` rope). **[FILL IN: pick the 16+ you actually discuss.]**

## Project 1 - Pixel & Filter Studio

**1. How does OpenCV represent a colour image? What goes wrong if BGR is treated as RGB? What do shape and dtype tell you?**
A colour image is a NumPy array of shape `(rows, cols, 3)`, i.e. `(height, width, channels)`, with `uint8` values 0-255. OpenCV orders the channels **B, G, R**. Displaying that array in a tool that assumes RGB swaps red and blue, so orange fish turn blue and blue water turns orange (tick the box in Tab 1). `shape` tells you size and whether the image is colour (3) or grayscale (2D); `dtype` tells you the value range and what happens on overflow (`uint8` wraps around if you add without `cv2.add`/`convertScaleAbs`).

**2. What did cropping, resizing, rotating or flipping do? How can interpolation change fine details?**
Crop is array slicing (use `.copy()` so you do not edit the original). Resize/rotate need interpolation: *nearest* keeps hard pixel blocks, *linear/cubic* smooth them, *area* is best for shrinking. Rotating with a non-right angle leaves black corners and resamples pixels, which softens thin lines. **[FILL IN: image, scale/angle, interpolation, what detail changed.]**

**3. Compare three filters on one photo.**
Box and Gaussian blur reduce noise but soften edges equally everywhere (Gaussian weights the centre more, so fewer artefacts). Median removes isolated noise and keeps step edges but deletes features thinner than half its kernel (see failure case 1). Bilateral smooths flat water while keeping strong edges, but is slower and can give a painted look. On `15113.png` the sharpness (variance of the Laplacian) was 35.9 originally; Gaussian k=5 -> 8.7, median k=15 -> 4.1, median k=31 -> 2.1, bilateral (d=9, 75/75) -> 17.4. So bilateral kept the most detail and median k=31 the least. *(check visually which one looks best; sharpness variance is a number, not a judgement of quality)*

**4. Kernel size or contrast change: one useful, one worse.**
Larger kernels remove more noise and more detail. Contrast alpha above ~2 clips highlights; CLAHE with a very high clipLimit amplifies noise. On the very dark `12348.png` (mean gray 33.9): CLAHE clipLimit 2, tile 8 lifts it to 53.4, clipLimit 12 to 84.1, and plain histogram equalization to 125.1. *(check visually: the larger the jump, the more likely noise and grain are amplified; decide which one you would call useful and which worse)*. Median k=31 on `15113.png` (failure case 1) is the kernel-size example.

**5. What did grayscale, HSV and the histogram help inspect, and what do they hide?**
Grayscale shows structure/brightness but hides colour; HSV separates colour (H) from purity (S) and brightness (V); the histogram shows exposure and colour-channel imbalance (underwater images usually have a weak red channel) but throws away *where* the pixels are. On `15426.png` the mean B/G/R values are 43/109/88, so the green channel dominates and blue is weak, which matches its green cast; on `12348.png` they are 34/37/29, i.e. almost black in every channel. **[FILL IN: what the histogram or HSV V-channel showed you.]**

## Project 2 - Color & Shape Detective

**6. HSV range vs grayscale threshold.**
HSV picks by colour, so it survives some brightness changes but fails when water tint shifts hue or when other things share the hue (the coral in failure case 2). Grayscale Otsu/adaptive thresholds pick by brightness only, so they fail when target and background have similar brightness, with shadows, or with light shafts. `15426.png` (orange dive-computer bands on green water): HSV gave exactly the 2 bands, while Otsu gave 8 contours and 16% white pixels because it only sees brightness. `12336.png` (trumpetfish): HSV found 1 contour that misses the green-yellow head, and Otsu was 35% white with 12 contours of rock and fish mixed. HSV struggled when the target's colour varies; Otsu struggled when target and background have similar brightness.

**7. What did morphology change?**
Opening (erode then dilate) removes small specks; closing fills small holes; dilation grows regions and can join neighbours; erosion can delete small targets. On `12336.png` the Otsu mask had 12 contours raw, 17 after opening (k=5, ellipse: the opening split regions apart) and 6 after closing with k=25 (it joined neighbouring regions). For the HSV mask the count stayed at 1. **[FILL IN: confirm on the overlay which regions merged or split.]**

**8. What do contours represent? What can area/bounding box measure and not tell you?**
A contour is the boundary of a connected white region in a binary mask. Area and bounding box measure size **in pixels** of that region. They cannot tell you what the object is, real-world size (no scale/depth/camera information), or whether one blob is several objects (or one object is split). Thresholding and contours do not recognise anything.

## Project 3 - Edge & Feature Explorer

**9. Sobel/Laplacian vs Canny.**
Sobel gives thick gradient responses and shows edge strength; Laplacian (second derivative) is very noise-sensitive. Canny smooths, thins edges to one pixel and links them with two thresholds, giving the cleanest lines but needing tuning. On `15113.png` (no blur) the white-pixel counts were Sobel (threshold 60) 6,070, Canny (60/150) 12,382 and Laplacian (threshold 30) 32,202; on `12433.png` they were 14,633 / 34,562 / 78,950. So the Laplacian is by far the noisiest (it responds to sand texture), Sobel is thick and sparse, and Canny keeps the thin blue line as a continuous curve. **[FILL IN: which real boundaries each missed, from the images.]**

**10. How did blur, edge thresholds and scale change the result? One example where useful detail vanished.**
Pre-blur removes texture edges (on `15113.png` a 9x9 blur cut Canny edge pixels from 12,382 to 3,041 while the blue line stayed; on `12433.png` from 34,562 to 5,554) but too much erases everything (failure case 3: a 21x21 blur gives zero Canny edges). Lower pyramid levels keep only coarse shapes. **[FILL IN: image + settings where a real boundary disappeared.]**

## Across the whole report

**11. Most surprising result.** **[FILL IN]**

**12. One failure per project (what, reason, next test).** See the *Failure cases* tab: P1 median k=31 on `15113.png`; P2 orange HSV on `12336.png`; P3 Canny after a 21x21 blur on `15113.png`.

**13. Visual judgments vs measurements.**
Judgments: "this looks sharper", "this overlay looks right". Measurements: contour area in pixels, number of edge pixels, number of ORB matches, rope-pixel change. Measurements do not prove correctness: a mask can have a sensible area and still be the wrong object, and no ground-truth labels were used.

**14. Pyramids and keypoints.**
An image pyramid repeatedly halves the image so the same detector can find large and small structures. Small experiment: on `12336.png` vs a copy rotated 30 degrees, ORB found 500 keypoints in each and 299 matches with Hamming distance <= 50 *(I did not verify these are geometrically correct matches)*. Keypoints (ORB) are distinctive local patches with descriptors, used to match the same scene across views (rotation, scale). They are cues, not object labels.

**15. One fundamental I understand well, one still confusing.** **[FILL IN, honestly.]**
