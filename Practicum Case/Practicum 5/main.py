# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


# Process Image
## Load Image
img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 5/chessboard.jpg')
## Convert to Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = np.float32(gray)
harris_result = cv2.cornerHarris(gray, 2, 5, 0.04)
# cv2.imshow('Harris', harris_result)
# cv2.waitKey(0)
# cv2.destroyAllWindows('q')

without_subpix = img.copy()
without_subpix[harris_result > 0.01*harris_result.max()] = [0, 0, 255] 



_, thresh = cv2.threshold(harris_result, 0.01*harris_result.max(), 255, 0)
thresh = np.uint8(thresh)
_, _, _, corner_centroid = cv2.connectedComponentsWithStats(thresh)

criteria = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.001)

corner_centroid = np.float32(corner_centroid)
enhanced_corner = cv2.cornerSubPix(gray, corner_centroid, (2, 2), (-1, -1), criteria)

#Plotting with Subpix
with_subpix = img.copy()
enhanced_corner = np.int16(enhanced_corner)
for corner in enhanced_corner:
    corner_y = corner[1]
    corner_x = corner[0]
    with_subpix[corner_y, corner_x] = [0, 255, 0]
# cv2.imshow('With Subpix', with_subpix)
# cv2.waitKey(0)
# cv2.destroyAllWindows('q')



# FAST AND ORB DETECTOR
directory = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 5/images'
for i, filename in enumerate(os.listdir(directory)):
    img = cv2.imread(directory + '/' + filename)

    # FAST
    fast = cv2.FastFeatureDetector_create()
    keypoint = fast.detect(img, None)
    fast_result = img.copy()
    cv2.drawKeypoints(img, keypoint, fast_result, color = [0, 0, 255])
    fast_result = cv2.cvtColor(fast_result, cv2.COLOR_BGR2RGB)

    # ORB
    orb = cv2.ORB_create()
    keypoint = orb.detect(img, None)
    orb_result = img.copy()
    cv2.drawKeypoints(img, keypoint, orb_result, color = [255, 0 , 0])
    orb_result = cv2.cvtColor(orb_result, cv2.COLOR_BGR2RGB)

    plt.figure(1, figsize = (7, 7))
    plt.subplot(len(os.listdir(directory)), 2, i*2+1)
    plt.imshow(fast_result)
    plt.title('FAST')
    plt.xticks([])
    plt.yticks([])

    plt.subplot(len(os.listdir(directory)), 2, i*2+2)
    plt.imshow(orb_result)
    plt.title('ORB')
    plt.xticks([])
    plt.yticks([])
plt.show()