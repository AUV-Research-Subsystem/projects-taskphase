# Project 2: Color & Shape Detective

## 1. HSV Color Thresholding

The original BGR image was converted into HSV color space.

The following HSV ranges were tested:
Blue: [90, 50, 40] to [130, 255, 255]
Green: [35, 50, 40] to [85, 255, 255]
The binary mask selected pixels within the specified color range.
Observation: Some underwater regions were selected along with parts of the sharks because similar colors appeared in the background.

## 2. Thresholding Comparison

Three methods were implemented:

- HSV color-range thresholding
- Fixed grayscale thresholding
- Otsu thresholding

HSV thresholding selected pixels based on color, whereas grayscale thresholding selected pixels based on intensity.

Otsu automatically calculated a threshold value.

## 3. Morphological Operations

Kernel size: 5x5

- Erosion reduced white regions.
- Dilation expanded white regions.
- Opening removed small white regions.
- Closing attempted to fill small gaps.

Observation: Erosion and opening removed several small regions from the original mask. Some useful image information was also lost.

## 4. Contour Detection

External contours were detected using cv2.findContours().
Contour area was calculated using cv2.contourArea().
Bounding boxes were generated using cv2.boundingRect().
Observation: Several small regions were detected around underwater textures. The contours did not consistently represent complete sharks.

## 5. Failure Case

The HSV mask selected parts of the underwater background instead of isolating complete sharks.

Possible reasons:
- Similar colors between objects and background.
- Uneven underwater lighting.
- Shadows and reflections.
- The selected HSV range was not specific enough.

What I would test next:

I would experiment with different HSV ranges, lighting conditions and morphological kernel sizes.

## 6. Conclusion

HSV thresholding, binary masks, morphology and contours are useful image-processing techniques.

However, these methods do not automatically recognize objects. They identify pixels and boundaries based on mathematical conditions.