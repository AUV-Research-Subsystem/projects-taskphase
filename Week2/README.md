# Week 2: OpenCV Image Lab

Dataset: [link to the Kaggle dataset]

## Project 1: Pixel & Filter Studio

### Screenshot 1: [what it shows]
![Input and output with settings](screenshots/p1_10139_all.png)
Image: 10139.png
Gaussian blur: kernel 5x5
Median blur: kernel 5
Bilateral filter: d=9, sigmaColor=75, sigmaSpace=75
CLAHE: clipLimit 2.0, tile grid 8x8
Resize: 50%, INTER_AREA
Rotate: 90° clockwise
Flip: horizontal
Crop: centre half of rows and columns

### Screenshot 2: Gaussian blur vs. bilateral filter
![Gaussian blur vs. bilateral filter on 10139.png](screenshots/p1_q3_filter_comparison.png)
10139.png. Gaussian 5x5 vs. bilateral d=9, sigmaColor=75, sigmaSpace=75.
Gaussian blurs by averaging nearby pixels using only distance, so it smooths everything equally and softens edges along with the noise. Bilateral also considers how similar the pixel values are, so it smooths flat areas like water and sand but holds back near strong edges. In your crops, the seagrass-to-sand boundary stays noticeably sharper with bilateral, while Gaussian leaves it hazy. The tradeoff is that bilateral can look a bit painted or flattened and is slower to compute. If you want to reduce noise without losing edges, bilateral is the better choice, and Gaussian is the simpler option for a quick, even blur.

### Screenshot 3: failure case
![Failure: median kernel 21 on [your filename]](screenshots/p1_failure_median21.png)
the seagrass turns into soft green blobs, the fish's spots are smoothed away, and the shadow edge on the sand is blurred. The original keeps those details.


### Answers
Q1. How does OpenCV represent a color image? What happens if BGR is treated as RGB? What do shape and dtype tell you?
As a NumPy array containing three colour channels: BGR (Blue, Green, Red).
Colours appear incorrect because the Red and Blue channels are swapped.
shape means Image dimensions: (height, width, channels).
dtype means data type of pixel values. For example, uint8 means values range from 0 to 255.

Q2. What did cropping, resizing, rotating, or flipping do to the image? How can interpolation change fine details?
Crop removes unwanted portions of an image by selecting a specific region.
Resize changes the image's width and height. It can make an image larger or smaller.
Rotate turns an image by a specified angle.
Flip mirrors an image horizontally or vertically.
Interpolation determines how pixel values are calculated when resizing the image.

![Nearest neighbour vs bicubic, 4x zoom](screenshots/p1_interpolation_nearest_vs_bicubic.png)

Nearest neighbour (left): The image looks blocky. You can see square patches of single colour, especially in the yellow area at the bottom left and along the vertical edge near x≈35. Each small pixel was copied into a square block, so fine detail looks chunky.
Bicubic (right): The same crop looks smoother. The square blocks are gone, and colour changes blend gradually. Edges look softer, but there are no hard-edged squares.


Q3. Compare at least three filters from Project 1 on the same photo.
Filter	Effect
Gaussian Blur	Reduces noise but also blurs edges and details.
Median Blur	Removes salt-and-pepper noise while preserving edges better.
Bilateral Filter	Reduces noise while preserving edges, but can remove fine details if too strong.looks more pixelated
![Gaussian, median, and bilateral filters on [your filename]](screenshots/p1_q3_filter_comparison.png)


Q4. What happened when you changed a kernel size or contrast setting?
Kernel size: Larger kernels produce stronger smoothing but remove more details.
Contrast: Increasing contrast makes differences between dark and bright regions more visible.

Useful setting: A moderate kernel size reduces noise while retaining details.

Worse setting: An excessively large kernel makes the image blurry and removes important features.

![Median kernel 5 vs 15, and CLAHE clip 2.0 vs 6.0, on [your filename]](screenshots/p1_q4_kernel_and_contrast.png)


Q5. What did grayscale, HSV, and a histogram help you inspect? What is hidden or changed by each?
Grayscale helped me see the basic shape and contrast of the scene: the fish stands out as a dark silhouette against bright sand, and the seagrass and shadows are easy to pick out. But it hides colour, so the blue water and green seagrass end up looking like similar greys. HSV let me look at colour in separate pieces. Hue showed which regions share a colour (fish, water, seabed), but it gets noisy on the whitish sand. Saturation showed how vivid each area is, but it hides the actual colour and brightness. Value showed brightness much like grayscale, without any colour information. The histogram gave me the overall brightness distribution, with one big peak for the water and fish and a smaller hump for the sand, which is useful for exposure and thresholding. What it hides is location, since it can't tell me where any of those pixels are in the image.

![Grayscale, HSV channels, and histogram on [your filename]](screenshots/p1_q5_grayscale_hsv_histogram.png)

## Project 2: Color & Shape Detective

### Screenshot 1: Works reasonably
![HSV mask on 10139.png](screenshots/p2_10139_hsv.png)
 In 10139.png, the HSV range H 35–85, S ≥ 40, V ≥ 40 picked out the green seagrass patches on the seabed (plus some dark greenish areas on the fish's back), giving 20 contours in total.

### Screenshot 2: Two methods compared
![HSV mask vs Otsu mask on 10139.png](screenshots/p2_10139_hsv_vs_otsu.png)
The HSV range mask captured the green seagrass patches (plus some greenish areas on the fish) but ignored the bright sand and water, while the Otsu grayscale mask simply split bright from dark, so it grabbed the whole sandy seabed and the fish's pale tail and missed the seagrass, which it cannot tell apart by colour.*

### Screenshot 3: Failure
![HSV mask on 112_img_.png: failure](screenshots/p2_112_img__hsv.png)
 the mask scattered into 162 tiny contours over the divers' bodies and the seabed instead of finding a clear target, likely because the murky teal haze washes out colour and pushes many unrelated pixels into the green hue range, so next I'd test correcting the colour cast (or applying CLAHE) before thresholding.


### Answers

Q6.In Project 2, compare HSV range thresholding with your grayscale threshold method. Which lighting or background conditions made each struggle?

 On 10139.png, the HSV mask (H 35–85, S ≥ 40, V ≥ 40) found the green seagrass and ignored the sand and water, because seagrass has a clear green hue. The Otsu grayscale mask only separates bright from dark, so it grabbed the whole bright sandy floor and couldn't pick out the seagrass. HSV struggles when haze or a colour cast shifts hues, as in the murkier images. Otsu struggles when the target and background have similar brightness, which is what happened.

Q7. What changed when you applied morphology to a mask? Did any operation remove part of a target or join unrelated regions?
![Mask before and after opening (5x5) on 10139.png](screenshots/p2_10139_morphology.png)

Opening with a 5x5 kernel cleaned the 10139 mask. The tiny stray specks and the thin horizontal streaks around the seagrass patches, and the main blobs came out smoother and more solid. Re-running opening on that mask crop gave roughly 13 contours instead of 21, so the contour count came down and was closer to the real number of regions. It also trimmed away some small, genuine seagrass fragments at the edges and made the outlines slightly blockier, so it removed a little of the target along with the noise. It didn't join unrelated regions, because opening only erodes and then dilates.

Q8.What do contours actually represent? What can contour area or a bounding box measure, and what can it not tell you?
 In 10139, each red contour is the outline of a white region in the HSV mask, around the seagrass patches and part of the fish. Contour area tells you how large each region is in pixels, and a bounding box tells you where it is and roughly how wide it spans. Neither tells you what the region is, since the fish and the seagrass both show up as plain contours. They also can't give real-world size, and the contour count of 20 includes small noise blobs, so it isn't a count of real objects.


Limitation is thresholding and contours find colour regions; they don't identify what the object is.

## Project 3: Edge & Feature Explorer

### Screenshot 1: Blur removes distracting edges
![Sobel, Canny, and blurred Canny on 10139.png](screenshots/p3_10139_edges.png)
10139.png. Canny 50/150 found 10,716 edge pixels; with a 5x5 Gaussian blur first, 2,741. The blur removed most of the fine texture edges, such as the speckled seagrass and sand detail and the spots inside the fish's body, along with faint noise edges. It kept the strong, clean outline of the fish and a few of the larger seagrass clusters, so the edge map became much cleaner but lost some real fine detail.

### Screenshot 2: Blur erases a useful boundary
![Sobel, Canny, and blurred Canny on 896_img_.png](screenshots/p3_896_img__edges.png)
896_img_.png. Canny found 5,261 edge pixels; with blur, 1,697. The blur removed most of the thin kelp frond edges in the centre and right, leaving only a few strong edges on the left kelp stalk, and the fish outline never showed up in either Canny result because its low-contrast blue body blends into the water (it's only faintly visible in the Sobel gradient).

### Screenshot 3: Failure
![Sobel, Canny, and blurred Canny on 112_img_.png](screenshots/p3_112_img__edges.png)
112_img_.png. Canny found 20,134 edge pixels; with blur, 5,273. The edge maps are faint and fragmented, with most of the detected edges coming from bubbles and small scattered bits while the divers' outlines are barely captured, likely because the murky haze lowers contrast so the gradients fall below the fixed 50/150 thresholds.

### Answers
Q9. In Project 3, compare Sobel with Canny. What boundaries did each show or miss?
![Sobel, Canny, and blurred Canny on 10139.png](screenshots/p3_10139_edges.png)
10139.png, Sobel shows soft, thick gradients everywhere: the fish outline, the spots on its body, the seagrass clutter and even faint changes in the sand. Canny gives thin, clean, one-pixel edges, so the fish outline is much clearer, but it keeps only the stronger edges and drops the weaker ones, like the soft shadow boundary on the sand. Sobel marks many edges that aren't clear boundaries but is noisy and hard to use directly, while Canny is cleaner but can miss faint boundaries.

Q10.How did blur, edge thresholds, and image scale change the result? Include one example where a useful detail disappeared.
![Sobel, Canny, and blurred Canny on 112_img_.png](screenshots/p3_112_img__edges.png)
Blur cut the edge pixels sharply: from 10,716 to 2,741 on 10139, from 5,261 to 1,697 on 896, and from 20,134 to 5,273 on 112. Most of what it removed was noise and fine texture, but useful detail went too: In the 896 figure, the thin edges on the left side stayed, and the fainter ones in the middle and right disappeared.