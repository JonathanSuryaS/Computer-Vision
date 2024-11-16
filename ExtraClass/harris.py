import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("ExtraClass/images/shapes.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = np.float32(gray)

harris = cv2.cornerHarris(gray, 2, 5, 0.04)
cv2.imshow("Harris Image", harris)
cv2.waitKey(0)


MAX_HARRIS_RESULT = 0.01*harris.max()
no_subpix = image.copy()

no_subpix[harris > MAX_HARRIS_RESULT] = [255, 0, 0]

_, thresh = cv2.threshold(harris, MAX_HARRIS_RESULT, 255, 0)
thresh = np.uint8(thresh)
_, _, _, corner_centroids = cv2.connectedComponentsWithStats(thresh)

criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.01)
corner_centroids = np.float32(corner_centroids)
enhanced_corner = cv2.cornerSubPix(gray, corner_centroids, (2, 2), (-1, -1))

yes_subpix = image.copy()
corner_centroids = np.int16(corner_centroids)

for centroid in corner_centroids:
    centroid_x = centroid[1]
    centroid_y = centroid[0]

    yes_subpix[centroid_y, centroid_x] = [0, 255, 0]

enhanced_corner = np.int16(enhanced_corner)
for corners in enhanced_corner:
    y = corners[1]
    x = corners[0]

    yes_subpix[y, x] = [0, 0, 255]

# Jika pakai plt, gambarnya jadiin BGR -> RGB
# imshow di cv2 (string, obj img), plt(obj, img)
# enumerate(os.listdir(directory))
# blur, medianBlue, Gaussian Blue, bilateral filter built - in function gaperlu user - defined function
# Histogram, equalization cv2.equalizeHist(obj img array)