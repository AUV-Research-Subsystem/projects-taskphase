### WEEK 2 Projects
APP URL: [Image Lab](https://week1-appapps-xftexy2fpfpdx9wr8wv2c2.streamlit.app/)
## Project 1:
This is a program that is useful to check how pixels are used in an image processing in computer vision. The program has the following features:
-> Details about the image
-> BGR and RGB difference
-> Resize with Interpolation
-> gaussian blur
-> Median blur
-> Bilateral filter
-> Histogram
-> Grayscale and HSV conversion(Hue, Saturation, Value)

q1.How does OpenCV represent a color image? What confusing result can happen if BGR is treated as RGB? What do shape and dtype tell you?
OpenCV represents an image with the  help of pixels and the pixels are represented in an array [height,width,colorchannels]. By default, openCV uses BGR (Blue,Green,Red) but Streamlit requires a RGB representation.
If BGR is  treated as RGB then the image is modified and displayed incorrectly. Shape tells us the array [height, width, channels] and dtype gives us the type of data used to represent pixel values.

Example: [Example_15003.png](screenshots/Screenshot%202026-12-19%20164443.png)

q2.What did cropping, resizing, rotating, or flipping do to the image? How can interpolation change fine details?
Resizing the image changes the width and height  of the  image.Interpolation determines how OpenCV calculates pixel values when the image dimensions change.Keeping the scale at 25%, i changed the interpolation.Resulted in a smoother transition in Linear than in nearest neighbour.Area and linear gave similar results for image 15003.png.
For image 448_img_.png , the results for Area Interpolation was smoother and had no disturbances.

q3.Compare at least three filters from Project 1 on the same photo. Which reduced noise, which preserved edges or texture, and what did each damage?
I compared three smoothing filters on the same underwater photograph to understand how they affect noise, texture and object boundaries.

[Question 3 screenshot](screenshots/Question3.png)

- Gaussian Blur: Kernel size 5 × 5, SigmaX = 0
- Median Blur: Kernel size 5
- Bilateral Filter: Diameter = 5, SigmaColor = 75, SigmaSpace = 75
Experimenting on image 681_img_.png

For this particular image, Bilateral Filter produced the best balance between smoothing and preserving important details.I learned that the choice of filter depends on the type
of image and the details that need to be preserved.Noise is reduced by all the filters but edges are preserved by bilateral filter. Gaussian filter damages fine patterns, median blur damages any isolated detail and edges and  bilateral filter  damages texture.

q4.What happened when you changed a kernel size or contrast setting? Show one useful setting and one that made the result worse.
Using Gaussian blur on image 709_img_.png
As the kernel size increases, more neighbouring pixels contribute to the weighted average.The larger kernel averaged pixel values over a wider region,reducing intensity differences that represented useful textures and boundaries.
Changing kernel size to 11,blurs  all the textures of the coral

[Question 4 screenshot](screenshots/Question4.png)

q5.What did grayscale, HSV, and a histogram help you inspect? What information is hidden or changed by each representation?
Grayscale: To represent intensity.Can be used to identify brightness,contrast
[Grayscale screenshot](screenshots/Grayscale.png)

HSV: used to represent hue, saturation and value ,hue gives the  color family, saturation gives the strength of a particular color while value gives the difference in brightness.
[HSV screenshot](screenshots/HSV.png)

Histogram : It represents the frequency of a particular intensity  in an image where higher value at  higher intensity represents a  brighter image.
[Histogram screenshot](screenshots/Histogram.png)

## Project  2:
This program is used to isolate colors in an image and differentiate regions based on masks and different variables. It has the following features:
->HSV variation
->Binary mask and mask overlay
->HSV and otsu threshold
->Modifications on mask: Erosion,Dilation,Opening,Closing
-> Contours and bounding boxes

q6.In Project 2, compare HSV range thresholding with your grayscale threshold method. Which lighting or background conditions made each struggle?
HSV thresholding selects pixels based upon HUE,Saturation and Value and these variables can be greatly affected while working with underwater data whereas otsu thresholding works with grayscale intensity and selects pixels based on that and depends relatively more on brightness and intensity.It can also suffer in casef a similar color intensity of background and the object to be detected.
Example Failure cases:

[HSV failure screenshot](screenshots/HSV_Fail.png)

[OTSU failure screenshot](screenshots/OTSU_fail.png)

q7. What changed when you applied morphology to a mask? Did any operation remove part of a target or join unrelated regions?
I implemented erosion, dilation, opening and closing to explore how different operations affect selected regions.A larger kernel affects a wider neighbourhood and can produce stronger structural changes.Yes, using Dilation connected a lot of unrelated portions of an image unneccesarily.and erosion removed parts necessary for the target.
CASES:

[Erosion screenshot](screenshots/Erosion.png)

[Dilation screenshot](screenshots/Dilation.png)

q8. What do contours actually represent? What can contour area or a bounding box measure, and what can it not tell you?
Contours represent boundaries of connected regions in objects of an image and bounding boxes are used to identify objects in the image. They can measure and provide information about selected region geometry but cannot determine identity of an object.Thresholding and contour alone cannot determine an object correctly especially if the image is in one single color tone.
Success:

[Q8 success screenshot](screenshots/Q8_success.png)

Failure:

[Q8 failure screenshot](screenshots/Q8_failure.png)

## Project 3:
This project works to understand how edges, boundaries and distinctive visual features can be extracted from underwater photographs.
It has the following features:
->Sobel VS Canny edges
->Effect of Gaussian blur on them
-> Image pyramid 
-> Edge Comparrison
-> ORB feature matching

q9. In Project 3, compare Sobel/Laplacian with Canny. What boundaries did each show or miss?
Comparing Sobel and canny in project 3,hhere,canny produces thinner but well connected edges whereas sobel produces brighter yet incomplete edges.Main boundaries were captured brighter by sobel but details were missing.

[Sobel vs Canny screenshot](screenshots/Sobel_VS_canny.png)

q10. How did blur, edge thresholds, and image scale change the result? Include one example where a useful detail disappeared.
The gaussian blur is used to smooth out any noise before edge extraction but increasing the blur by increasing the kernel size may result in removal of important details with thin boundaries that merge with the background.Edge thresholds are used to define what edges are kept and what are removed.Reducing image resolution using image pyramids decreases the amount of fine detail available for edge detection. Larger features are retained and smaller aren't.

Testing on sample data, we have observed that an excessive blur gets rid of important details.Also changing the scaling, increased the edge density which depicts that an increased edge density does not mean better edge detection as it is calculated with the lower pixel value of the scaled down image.

[Edge density screenshot](screenshots/edge_density.png)

[Blur failure screenshot](screenshots/blur_failure.png)

[Q10 comparison screenshot](screenshots/Q10_comparison.png)

q11. Which project result was most surprising? Explain the image, settings, and outcome.
The most surprising result was for me in project 1 with Bilateral Filter where the minute details like the coral patterns are accentuated keeping the rest of the details blurred.The image used had a blue background and orange coral patterns that were compared on a kernel size of 9.Bilateral filter gave the most accurate detection of human figures and coral patterns.

[Coral detection screenshot](screenshots/Coral_detection.png)

q12. Show at least one failure from each project. For each, state what went wrong, one likely reason, and one change you would test next.
Failures for each project have been mentioned with each question.

q13.Which results are visual judgments, and which are measurements? What can your measurements not prove?
Visual judgements include judging factors like is the image cleear,whether a mark isolates intended region and how an overlay affects an image by looking at it. Measurements give numerical values to determine the application of different features and the processing effects like edge density, pixel count before and after of canny feature.
Measurements like edge density cannot prove that edges have changed significantly ornot because an increase in edge density isn't able to prove that edge density has increased in a reduced scale image.

q14.What are image pyramids and keypoints for?
Image pyramids represents the same photo at different resolutions.It can be useful for multi scale feature detection, image matching,analysing structures in an image at different sizes.
Keypoints are the points of an image that are distinctive in nature like edges, corners, intersections and can be detevcted via intensity and brightness difference.Here, ORB is used to detect keypoints

q15. What is one OpenCV fundamental you understand well now, and one that still feels confusing?
I understand filters like Gaussian filter, Median filter and Bilateral Filter well that are required for noise reduction an dare needed for any further processing. I understand the difference between BGR and RGB and grayscale as well. I had difficulty understanding ORB and how keypoints are  calculated and how they are used for image feature matching further.Inalso find it quite tricky to manipulate the thresholds for changing the outputs.