# Project 3: Edge & Feature Explorer

## Experimental settings
- Sobel kernel: `3 x 3`
- Laplacian kernel: `3 x 3`
- Canny thresholds: `100, 200`
- Additional Canny comparisons: `50, 100` and `150, 250`
- Gaussian blur before Canny: `5 x 5`
- Image pyramid: three `cv2.pyrDown()` operations

## Method descriptions
- Sobel estimates first-order intensity gradients in horizontal and vertical directions.
- Laplacian responds to second-order intensity changes.
- Canny uses smoothing, gradient calculation, non-maximum suppression and hysteresis thresholding to produce thin edges.

## Observations
Complete this section after running the scripts and inspecting the saved screenshots. Record which boundaries are visible, which are missed, and whether texture creates distracting edges.

## Blur experiment
Compare `Canny (100, 200)` without blur against Canny after a 5x5 Gaussian blur. Record any distracting edges removed and any thin boundaries lost.

## Threshold experiment
Compare Canny settings `(50, 100)`, `(100, 200)` and `(150, 250)`. Record how the number and continuity of edges change.

## Image pyramid and rotation
The image pyramid shows the image at progressively smaller resolutions. Record which fine details disappear at lower levels. The rotation comparison shows that the image orientation changes while edge detection still operates on the rotated grayscale image.

## Failure case
Choose a real screenshot where a useful thin boundary disappears after blur or where texture creates unwanted edges. Record the filename, settings, what happened, a likely reason, and one parameter change to test next.

## Six-image results
Add the six generated comparison screenshots from `screenshots/project3/six_image_tests/` and write one or two observations for each image.
