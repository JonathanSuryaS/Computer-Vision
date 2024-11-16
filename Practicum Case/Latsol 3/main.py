# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Define PATH
## Dataset
PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 3/Dataset/Data'

# Preprocessing Data
## Load object image
image = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 3/Dataset/Object.jpg')
### Preprocess object image
#### RGB format
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#### Convert to Grayscale
gray_object = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2GRAY)
#### Apply median blur
gray_object = cv2.medianBlur(gray_object, 3)
#### Apply Histogram Equalization
gray_object = cv2.equalizeHist(gray_object)
## Load Asset image
assets = []
for file in os.listdir(PATH):
    image = cv2.imread(PATH+ '/' + file)
    assets.append(image)

# Detector & Descriptor
## Define detectory & descriptor 
detector = cv2.SIFT_create()
## Object keypoint & descriptor
object_keypoint, object_descriptor = detector.detectAndCompute(gray_object, None)
object_descriptor = np.float32(object_descriptor)

# best_match
best_match = 0

# Main code
for image in assets:
    rgb_asset = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Preprocess image
    ## Convert to grayscale
    asset = cv2.cvtColor(rgb_asset, cv2.COLOR_BGR2GRAY)
    ## apply median blur
    asset = cv2.medianBlur(asset, 3)
    ## Histogram equalize
    asset = cv2.equalizeHist(asset)

    # Asset keypoint & descriptor
    asset_keypoint, asset_descriptor = detector.detectAndCompute(asset, None)
    asset_descriptor = np.float32(asset_descriptor)

    # Feature Matching
    INDEX_KD_TREE = 0
    INDEX_PARAMS = dict(algorithm = INDEX_KD_TREE)
    SEARCH_PARAMS = dict(checks = 50)
    flann = cv2.FlannBasedMatcher(INDEX_PARAMS, SEARCH_PARAMS)
    matches = flann.knnMatch(object_descriptor, asset_descriptor, 2)

    # current_match
    current_match = 0
    valid_matches = [[0, 0] for i in range(len(matches))]

    # Lowe's ratio
    for i, (FB, SB) in enumerate(matches):
        if FB.distance < 0.7 * SB.distance:
            valid_matches[i] = [1, 0]
            current_match += 1
    
    if best_match < current_match:
        best_match = current_match
        best_match_data = {
            'image': rgb_asset,
            'keypoint': asset_keypoint,
            'descriptor': asset_descriptor,
            'matches': matches,
            'matches_mask': valid_matches
        }

result = cv2.drawMatchesKnn(
    rgb_image,
    object_keypoint,
    best_match_data['image'],
    best_match_data['keypoint'],
    best_match_data['matches'],
    None,
    matchesMask=best_match_data['matches_mask'],
    matchColor=[0, 0, 255],
    singlePointColor=[0, 255, 0]
)

plt.title('Best matched image')
plt.imshow(result)
plt.show()