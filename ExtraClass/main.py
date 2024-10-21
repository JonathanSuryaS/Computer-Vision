import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

img_object = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/ExtraClass/images/box.png')
img_scene = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/ExtraClass/images/box_in_scene.png')

surf = cv2.SIFT_create()

keypoint_obj, des_obj = surf.detectAndCompute(img_object, None)
keypoint_scene, des_scene = surf.detectAndCompute(img_scene, None)

des_obj = des_obj.astype("f")
des_scene = des_scene.astype("f")

FLANN_INDEX_KDTREE = 0
index_params = dict(algorithm = FLANN_INDEX_KDTREE)
search_params = dict(checks = 50)

flann = cv2.FlannBasedMatcher(index_params, search_params)

matches = flann.knnMatch(des_obj, des_scene, 2)

matches_mask = []
for i in range(0, len(matches)):
    matches_mask.append([0, 0])

total_match = 0

for i, (m, n) in enumerate(matches):
    if m.distance < 0.7 * n.distance:
        total_match += 1
        matches_mask[i] = [1, 0]

img_matches = cv2.drawMatchesKnn(
    img_object, keypoint_obj, img_scene, keypoint_scene,
    matches, None, matchColor=[255, 0, 0], singlePointColor=[0, 255, 0], matchesMask=matches_mask
)

plt.imshow(img_matches)
plt.show()