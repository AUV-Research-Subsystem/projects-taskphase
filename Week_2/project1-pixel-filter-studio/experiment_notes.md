# Project 1: Pixel & Filter Studio

## Dataset

Number of images tested: 6

Dataset: Kaggle UIEB Underwater Images

## Experiments

### 1. Gaussian Blur
Kernel size: 5x5

Observation:

### 2. Median Blur
Kernel size: 5x5

Observation:

### 3. Bilateral Filter
Diameter: 9
Sigma Color: 75
Sigma Space: 75

Observation:

### 4. Brightness Adjustment
Beta: +35

Observation:

### 5. CLAHE
Clip Limit: 2.0
Tile Grid Size: 8x8

Observation:

## Failure Case

Image filename:

Operation:

What went wrong:

Possible reason:

What I would test next:
# Six-Image Experiment Results

## Experimental Setup

Six underwater photographs from the UIEB dataset were selected for testing.

The following operations were applied:

| Operation | Parameters |
|---|---|
| Gaussian Blur | Kernel: 5×5 |
| Median Blur | Kernel: 5×5 |
| Bilateral Filter | Diameter: 9, Sigma Color: 75, Sigma Space: 75 |
| Brightness Adjustment | Beta: +35 |
| CLAHE | Clip Limit: 2.0, Tile Grid: 8×8 |

## Individual Observations

### 1. 913_img_.png
The photograph contains several colorful fish.

Gaussian and median filtering smooth the fish scales and reduce fine details. Bilateral filtering maintains some of the fish boundaries while smoothing the image.

### 2. 912_img_.png
The photograph contains an orange fish against a blue background.

The original image is already relatively soft. Applying additional filters does not produce a substantial improvement and can further reduce the visibility of fine details.

### 3. 911_img_.png
The photograph shows an underwater shipwreck.

The filters smooth the ship's textures. Bilateral filtering retains some important structural boundaries.

### 4. 12348.png
The photograph contains a shark in a dark underwater environment.

CLAHE reveals additional texture in the darker regions. However, some background variations also become more visible.

### 5. 12324.png
The photograph contains sharks and rocky underwater surfaces.

Brightness adjustment improves visibility. CLAHE enhances the texture of the rocks and makes some previously less-visible details easier to observe.

### 6. 12290.png
The photograph contains a shark surrounded by underwater rocks.

CLAHE enhances local contrast and makes the shark boundaries and surrounding textures more visible.

## Failure Case

Image: 912_img_.png

Operation: Gaussian Blur and Median Blur.

What went wrong:
The original photograph already has relatively soft details. Applying additional smoothing makes some fine features of the fish less distinct.

Possible reason:
The filters average or replace pixel values within neighbouring regions, which can remove useful high-frequency details.

What I would test next:
I would compare smaller kernel sizes, such as 3×3, and investigate whether a lighter filtering operation preserves more detail.

## Overall Conclusion

The experiments demonstrate that different image-processing operations have different effects depending on the original image conditions.

A filter that works well on one underwater photograph may not produce equally useful results on another.

Therefore, image-processing parameters should be selected based on the image's brightness, texture, noise and important boundaries.