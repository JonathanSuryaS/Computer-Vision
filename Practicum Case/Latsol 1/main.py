# Feature Matching -> FAST, ORB, SIFT

# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Process Image
## Load image object 
obj_img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 1/Dataset/Object.jpg')
obj_img = cv2.cvtColor(obj_img, cv2.COLOR_BGR2RGB)
### Convert to grayscale color
gray_obj = cv2.cvtColor(obj_img, cv2.COLOR_BGR2GRAY)
### Blur
gray_obj = cv2.medianBlur(gray_obj, 3)
### Equalize Hist
# gray_obj = cv2.equalizeHist(gray_obj)

## Load image target
PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 1/Dataset/Data/'
targets = []
for path in os.listdir(PATH):
    # inget ada os.join disini atau gunakan +
    image = cv2.imread(PATH + path)
    targets.append(image)

# keypoint detector & descriptor
detector = cv2.SIFT_create()
### Object
obj_keypoint, obj_descriptor = detector.detectAndCompute(gray_obj, None)
obj_descriptor = np.float32(obj_descriptor)

# Buat nentuin best match
best_match = 0

# Main code
for idx, target in enumerate(targets):
    # Preprocess image
    ## Convert to Grayscale
    gray_target = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    ## Median blur
    gray_target = cv2.medianBlur(gray_target, 3)
    ## Equalize Hist
    gray_target = cv2.equalizeHist(gray_target)

    # Keypoint detector
    ## Target
    target_keypoint, target_descriptor = detector.detectAndCompute(gray_target, None)
    target_descriptor = np.float32(target_descriptor)

    # Feature matching
    FLANN_INDEX_KDTREE = 0
    INDEX_PARAMS = dict(algorithm = FLANN_INDEX_KDTREE)
    SEARCH_PARAMS = dict(checks = 100)
    flann = cv2.FlannBasedMatcher(INDEX_PARAMS, SEARCH_PARAMS)
    matches = flann.knnMatch(obj_descriptor, target_descriptor, 2)
    valid_matches = []

    for i in range(len(matches)):
        valid_matches.append([0, 0])
    
    # Current match 0
    current_match = 0

    # Lowe's ratio
    for i, (FB, SB) in enumerate(matches):
        if FB.distance < 0.7*SB.distance:
            valid_matches[i] = [1, 0]
            current_match += 1
    if best_match < current_match:
        rgb_image = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)
        best_match = current_match
        best_match_data = {
            'image_data': rgb_image,
            'keypoint': target_keypoint,
            'descriptor': target_descriptor,
            'matches': matches,
            'matches_mask': valid_matches
        }
    
print('Hello')

result = cv2.drawMatchesKnn(
    obj_img,
    obj_keypoint,
    best_match_data['image_data'],
    best_match_data['keypoint'],
    best_match_data['matches'],
    None,
    matchesMask = best_match_data['matches_mask']
)
plt.figure()
plt.imshow(result)
plt.title('Matching image')
plt.show()





