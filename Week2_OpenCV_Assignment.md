# Week 2: OpenCV Image Lab — Explore Images from Pixels to Features

**Deadline: Monday night, 11:59pm, December 21, 2026**

This week is a hands-on overview of **core OpenCV image-processing fundamentals**. You will build three small tools using underwater photographs: an image and filter studio, a color-and-shape explorer, and an edge-and-feature investigator. The projects teach general image-processing skills; the underwater images are simply the shared material you will experiment on.

Use the shared [Kaggle UIEB underwater image dataset](https://www.kaggle.com/datasets/larjeck/uieb-dataset-raw) for all three projects. Use a consistent sample of at least **16 images** with visibly different colors, brightness, textures, and subjects; you do not need the full dataset. You may also add a few of your own photos, but keep the shared sample for your comparisons.

For presenting your work, choose **one** route: deploy an interactive app that brings the three projects together, or submit a deeply documented Jupyter notebook/README with screenshots and answers to the questions below. The deployed app can use three tabs or pages. You do not need to provide setup instructions. Details for both routes are in “Show your work.”

This is a fast introduction to the most useful OpenCV fundamentals, not a requirement to learn every OpenCV module or API in one week. Focus on understanding what each operation does, when it helps, and when it fails. Resources and weekly instructions will also be shared in WhatsApp.

## Topics to learn

- What an image is in code: rows, columns, channels, pixels, data types, and value ranges.
- Reading, displaying, saving, and resizing images; image dimensions; BGR versus RGB.
- Accessing pixels and regions of interest (cropping); drawing lines, shapes, and text; copying images safely.
- Grayscale and color spaces, especially BGR, RGB, and HSV, and when each is useful.
- Image arithmetic, blending, bitwise operations, and masks.
- Histograms, brightness and contrast, histogram equalization, and CLAHE.
- Smoothing and denoising: average/box blur, Gaussian blur, median blur, and bilateral filtering.
- Sharpening and custom kernels; what a convolution kernel changes in an image.
- Geometric transforms: resize, rotate, flip, translate, affine/perspective warp, and interpolation.
- Thresholding: fixed, adaptive, Otsu, and color-range thresholding.
- Morphology: erosion, dilation, opening, and closing; how kernel size and shape matter.
- Gradients and edges: Sobel, Laplacian, and Canny; what edges preserve and discard.
- Contours and simple shape measurements; why a contour is not automatically an object detector.
- Image pyramids and why computer vision systems use multiple image scales.
- A first look at keypoints/features (such as ORB) and video frames; these are overview topics, not required full implementations.
- Parameter choice, visual comparison, failure cases, and why a visually pleasing result is not automatically a correct result.

## Beginner-friendly learning resources

Follow these in order. For each operation, run a small example, change one parameter, save the before-and-after result, and write what changed.

| Order | Resource | Learn from it |
|---|---|---|
| 1 | [OpenCV-Python Tutorials](https://docs.opencv.org/4.13.0/d6/d00/tutorial_py_root.html) | Use the table of contents as your map through core image operations, image processing, and video basics. |
| 2 | [Basic Operations on Images](https://docs.opencv.org/4.5.5/d3/df2/tutorial_py_basic_ops.html) and [Operations with Images](https://docs.opencv.org/4.13.0/d5/d98/tutorial_mat_operations.html) | Image shape, data type, pixels, regions of interest, copying, and basic array operations. |
| 3 | [Changing Colorspaces](https://docs.opencv.org/4.8.0/df/d9d/tutorial_py_colorspaces.html) and [Drawing Functions](https://docs.opencv.org/4.13.0/dc/da5/tutorial_py_drawing_functions.html) | BGR, grayscale, HSV, and drawing annotations on images. |
| 4 | [Geometric Transformations](https://docs.opencv.org/4.7.0/da/d6e/tutorial_py_geometric_transformations.html) | Resize, rotate, translate, affine transform, and perspective warp. |
| 5 | [Smoothing Images](https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html) and [Histogram Equalization](https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html) | Compare common blur filters, contrast adjustment, equalization, and CLAHE. |
| 6 | [Image Thresholding](https://docs.opencv.org/4.13.0/d7/d4d/tutorial_py_thresholding.html), [Morphological Transformations](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html), and [Contours](https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html) | Make masks, clean them, and find their boundaries. |
| 7 | [Image Gradients](https://docs.opencv.org/4.x/d5/d0f/tutorial_py_gradients.html), [Canny Edge Detection](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html), and [Image Pyramids](https://docs.opencv.org/4.13.0/d4/d1f/tutorial_pyramids.html) | Detect edges and explore image scale. |
| 8 | [Getting Started with Videos](https://docs.opencv.org/4.13.0/dd/d43/tutorial_py_video_display.html) and [ORB](https://docs.opencv.org/4.5.3/d1/d89/tutorial_py_orb.html) | Optional first look at video frames and image keypoints/features. You only need to explain what these tools are for this week. |
| Dataset | [Kaggle UIEB — Raw Underwater Images](https://www.kaggle.com/datasets/larjeck/uieb-dataset-raw) | Use a small, varied sample for the three projects. Check the Kaggle page for current download instructions and dataset terms. |
| Optional | [OpenCV Python beginner course](https://www.youtube.com/watch?v=44xdiWLm4Xo) | Use its image loading, filtering, thresholding, and edge chapters as a visual walkthrough. |

## Three projects to build

Build each project as a small, understandable tool. It should let someone change an image or setting, see the result, and learn what the operation did. Keep the interface simple; the important work is the experiment and explanation.

### Project 1 — Pixel & Filter Studio

Build an image explorer that helps a user inspect and transform a photo. Include basic image information and at least four operations from the list below.

Your tool should:

- Load a photo and show its width, height, channel count, and data type.
- Display it correctly, making sure BGR/RGB conversion is handled.
- Let the user crop a region or resize, rotate, or flip the image.
- Include at least **three** of these: grayscale/HSV channel view, histogram, brightness/contrast adjustment, Gaussian blur, median blur, bilateral filtering, sharpening, histogram equalization, or CLAHE.
- Show the original and result side by side and let the user reset or download the result.
- Test the operations on at least **six underwater images** with visibly different color, brightness, texture, or detail. Include one case where an operation removes useful detail or creates an unwanted effect.

**Concepts practiced:** image arrays and properties, image I/O, BGR/RGB, color spaces, crops and geometric transforms, histograms, smoothing, and contrast.

### Project 2 — Color & Shape Detective

Build a simple tool that lets a user isolate a colored region and inspect shapes in the resulting mask. Convert to HSV, provide adjustable color ranges, clean the mask, and draw detected contours on the original image.

Your tool should:

- Show the original image, binary mask, and mask overlay together.
- Include adjustable HSV range controls and explain what hue, saturation, and value mean.
- Let the user compare at least two thresholding approaches: an HSV color range and one of fixed, adaptive, or Otsu grayscale thresholding.
- Let the user apply erosion, dilation, opening, or closing to change the mask.
- Draw contours and optionally show simple measurements such as area or bounding-box size.
- Test at least **six underwater images** with different subjects or visual conditions. Include one result that works reasonably and one failure caused by lighting, similar colors, shadows, or background texture.
- State clearly that thresholding and contours do not automatically recognize what an object is.

**Concepts practiced:** color spaces, thresholding, masks, bitwise operations, morphology, contours, and basic shape measurements.

### Project 3 — Edge & Feature Explorer

Build a tool that reveals edges, boundaries, and visual features in a photo. Compare Sobel or Laplacian gradients with Canny edges. Let a user change edge settings and inspect the effect of applying a small blur first.

Your tool should:

- Show the original, grayscale image, and processed result together.
- Let the user choose between at least two edge methods and adjust relevant thresholds.
- Include a geometric transform or image-pyramid view to show how scale, rotation, or perspective changes what the tool sees.
- Test at least **six underwater images** with different textures and shapes. Include one case where blur removes distracting edges and one where it erases a thin or useful boundary.
- As an optional stretch, detect ORB keypoints on two views of the same photo (for example, original and rotated) and show how many features match.
- Explain that an edge or keypoint is a visual cue, not a semantic label: it does not tell the system what the object is.

**Concepts practiced:** gradients, Sobel/Laplacian, Canny, thresholds, blur before edge detection, geometric transforms, image pyramids, and optionally keypoints/features.

### Shared experiment rules

- Use the **same sample of at least 16 underwater images** across all three projects. Choose images with different visible colors, brightness, textures, and subjects.
- Record image filenames and operation settings for every result you discuss.
- Change one major parameter at a time when possible.
- Include at least one failure example per project. Explain what went wrong and one thing you would test next.
- The underwater domain is the context for the examples, not a requirement to build an AUV tool. Do not claim an operation “recognizes” or “detects” an object unless you implement and evaluate a recognition method. This week is about general image-processing fundamentals.
- Do not commit the full dataset to GitHub. Include the Kaggle link and download instructions instead.

## Show your work without asking the reviewer to run your code

Choose one of these two presentation routes. In both routes, push the source code to your own branch and make it possible to understand what each project does, what settings you tested, and where it failed.

### Route A — Deploy the interactive app

Build one app with a page or tab for each project and deploy it somewhere the reviewer can open without logging in. Put the live URL at the top of `Week2/README.md`.

The app should let the reviewer:

- Try each of the three tools on an image and change its important settings.
- See the original and processed outputs together.
- Compare at least two methods/settings for each project.
- Open at least one documented failure case per project.
- Read your short explanations of the operations and what you learned. Include an **Experiment Notes** page/section in the app that answers the final questions below, or link to a notebook/report that answers them.

A screenshot gallery is optional for this route, but can help if the hosted app is temporarily unavailable. Keep the source code on your branch.

### Route B — Submit a documented notebook or README

If you do not deploy the app, submit either one well-documented Jupyter notebook **or** a detailed `Week2/README.md`. It must answer every question in the next section and include evidence from all three projects.

Include at least **three screenshots per project**:

1. Main input and output, with the operation and settings visible.
2. A comparison of two methods or settings on the same image.
3. A failure case with a caption explaining what went wrong.

Add captions, filenames, and parameter values so the reviewer can interpret every image without running the code. Include the source code in the branch. The notebook/README should read as a complete report, with the code or clear links to it, screenshots, interpretations, and answers to every question. Setup instructions are not needed.

## Questions your report or app must answer

For Route B, submit **one Jupyter notebook or a detailed `Week2/README.md`**. Use it as an experiment report across all three projects. For Route A, answer these questions in an in-app Experiment Notes section or link to a notebook/report that answers them. Answer in your own words:

1. How does OpenCV represent a color image? What confusing result can happen if BGR is treated as RGB? What do `shape` and `dtype` tell you?
2. What did cropping, resizing, rotating, or flipping do to the image? How can interpolation change fine details?
3. Compare at least three filters from Project 1 on the same photo. Which reduced noise, which preserved edges or texture, and what did each damage?
4. What happened when you changed a kernel size or contrast setting? Show one useful setting and one that made the result worse.
5. What did grayscale, HSV, and a histogram help you inspect? What information is hidden or changed by each representation?
6. In Project 2, compare HSV range thresholding with your grayscale threshold method. Which lighting or background conditions made each struggle?
7. What changed when you applied morphology to a mask? Did any operation remove part of a target or join unrelated regions?
8. What do contours actually represent? What can contour area or a bounding box measure, and what can it not tell you?
9. In Project 3, compare Sobel/Laplacian with Canny. What boundaries did each show or miss?
10. How did blur, edge thresholds, and image scale change the result? Include one example where a useful detail disappeared.
11. Which project result was most surprising? Explain the image, settings, and outcome.
12. Show at least one failure from each project. For each, state what went wrong, one likely reason, and one change you would test next.
13. Which results are visual judgments, and which are measurements? What can your measurements not prove?
14. What are image pyramids and keypoints for? You may answer from a small experiment or from the learning resources.
15. What is one OpenCV fundamental you understand well now, and one that still feels confusing?

## Submit by Monday night

On your own GitHub branch, make a `Week2/` folder containing your three projects and **one** presentation route:

```text
Week2/
├── app.py                         # if using Route A; one app with three tabs/pages
├── project1-pixel-filter-studio/
│   └── source files
├── project2-color-shape-detective/
│   └── source files
├── project3-edge-feature-explorer/
│   └── source files
├── README.md                      # live app URL for Route A, or full report for Route B
├── Week2_opencv_fundamentals_report.ipynb  # Route B alternative to a detailed README
└── screenshots/                   # required for Route B; optional for Route A
```

For **Route A**, the app must be deployed and the live URL must be in `README.md`. Keep the final questions answered in the app’s Experiment Notes section or a linked report. For **Route B**, use either the notebook or the README as the full report; answer all final questions and include the required screenshots. You do not need to include setup instructions. Keep the code for all three projects in the branch (the notebook itself may contain the code for Route B), and do not commit the full Kaggle dataset; include its link instead.

Push the work to your own branch by **Sunday night, December 20, 2026**. Share the branch link when it is ready for review.
