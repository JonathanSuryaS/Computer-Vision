# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Preprocess data
## Define PATH
PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 1/Dataset'
## Load object image
object = cv2.imread(os.path.join(PATH, 'Object.jpg'))
## Preprocess Object Image
### Convert to RGB format
object = cv2.cvtColor(object, cv2.COLOR_BGR2RGB)
### Convert to Grayscale
gray_object = cv2.cvtColor(object, cv2.COLOR_BGR2GRAY)
### Apply median blur
gray_object = cv2.medianBlur(gray_object, 3)
### Equalize Histogram
gray_object = cv2.equalizeHist(gray_object)
## Load aaset image
assets = []
for file in os.listdir(os.path.join(PATH, 'Data')):
    image = cv2.imread(os.path.join(PATH, "Data", file))
    assets.append(image)

# Keypoint detection & description
## Define keypoint detector & descriptor
detector = cv2.SIFT_create()
## Object keypoint & descritor
object_keypoint, object_descriptor = detector.detectAndCompute(gray_object, None)
object_descriptor = np.float32(object_descriptor)

# best match
best_match = 0

# Main code
for image in assets:
    # Preprocess asset image
    ## Convert to RGB format
    rgb_asset = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    ## Convert to Grayscale
    asset = cv2.cvtColor(rgb_asset, cv2.COLOR_BGR2GRAY)
    ## Apply median blur
    asset = cv2.medianBlur(asset, 3)
    ## Equalize histogram
    asset = cv2.equalizeHist(asset)

    # Asset keypoint & descriptor
    asset_keypoint, asset_descriptor = detector.detectAndCompute(asset, None)

    # Feature matching
    INDEX_KD_TREE = 0
    INDEX_PARAMS = dict(algorithm = INDEX_KD_TREE)
    SEARCH_PARAMS = dict(checks = 50)
    flann = cv2.FlannBasedMatcher(INDEX_PARAMS, SEARCH_PARAMS)
    matches = flann.knnMatch(object_descriptor, asset_descriptor, 2)

    # current match
    current_match = 0
    valid_matches = [[0, 0] for i in range(len(matches))]

    # Lowe's ratio
    for i, (FB, SB) in enumerate(matches):
        if FB.distance < 0.7*SB.distance:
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
    object,
    object_keypoint,
    best_match_data['image'],
    best_match_data['keypoint'],
    best_match_data['matches'],
    None,
    matchesMask=best_match_data['matches_mask'],
    matchColor=[255, 0, 0],
    singlePointColor=[0, 0, 255]
)

plt.title('Best matched image')
plt.imshow(result)
plt.show()