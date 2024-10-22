# Canny, Sobel, Laplacian
# Libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load Image
img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 4/flower.jpg')
## Resize image
scale_percent = 45
width, height = int(img.shape[1] * scale_percent/100), int(img.shape[0] * scale_percent/100)
dim = (width, height)
resized_img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
## Convert to Grayscale
gray_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)
## Plot
gray_img_bgr = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
res = cv2.hconcat([resized_img, gray_img_bgr])
# cv2.imshow('Original and Gray Converted image', res)
# cv2.waitKey(0)


# Laplacian Edge Detector
## Laplacian Without Gaussian
laplacian_without_gaussian = cv2.Laplacian(gray_img, cv2.CV_64F)
laplacian_without_gaussian = np.uint8(np.abs(laplacian_without_gaussian))

## Laplacian With Gaussian
gaussian_blur = cv2.GaussianBlur(gray_img, (11, 11), 5.0)
laplacian_with_gaussian = cv2.Laplacian(gaussian_blur, cv2.CV_64F)
laplacian_with_gaussian = np.uint8(np.abs(laplacian_with_gaussian))

laplacian_res = np.hstack((laplacian_without_gaussian, laplacian_with_gaussian))
#laplacian_res = cv2.hconcat([laplacian_without_gaussian, laplacian_with_gaussian])
# cv2.imshow('Laplacian without and with Gaussian', laplacian_res)
# cv2.waitKey(0)


# Sobel detector -> X & Y
sobel_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, 5)
sobel_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, 5)
sobel_res = np.hstack((sobel_x, sobel_y))
# cv2.imshow('Sobel X and Sobel Y', sobel_res)
# cv2.waitKey(0)


# Canny edge detector
canny = cv2.Canny(gray_img, 100, 200)
# cv2.imshow('Canny', canny)
# cv2.waitKey(0)

res_image = [
    gray_img, laplacian_without_gaussian, laplacian_with_gaussian,
    sobel_x, sobel_y, canny
]

res_desc = [
    'Original', 'LAPLACIAN WITHOUT GAUSSIAN', 'LAPLACIAN WITH GAUSSIAN',
    'SOBEL X', 'SOBEL Y', 'CANNY'
]

plt.figure(figsize = (10, 6))
for i, (image, desc) in enumerate(zip(res_image, res_desc)):
    plt.subplot(2, 3, (i + 1))
    plt.imshow(image, cmap='gray')
    plt.title(desc)
    plt.xticks([])
    plt.yticks([])
plt.show()