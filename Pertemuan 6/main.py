# jangan lupa ganti confg jadi compvis di lab

# libraries
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
    
# path
PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 6/Dataset/'
object = cv2.imread(PATH + 'Object.jpg')
object = cv2.cvtColor(object, cv2.COLOR_BGR2RGB)

# load image
DATA_PATH = PATH + "Data/"
data = []
for image_path in os.listdir(DATA_PATH):
    image_path = DATA_PATH + image_path
    image_data = cv2.imread(image_path)
    data.append(image_data)


# Processing Image
## Grayscale
grayscale_object = cv2.cvtColor(object, cv2.COLOR_BGR2GRAY)
## Median blur
grayscale_object = cv2.medianBlur(grayscale_object, 3)
## Equalize Histogram
grayscale_object = cv2.equalizeHist(grayscale_object)


# Feature Detector
## SIFT
sift = cv2.SIFT_create()
target_keypoint, target_descriptor = sift.detectAndCompute(grayscale_object, None)
# None -> artinya kita ingin satu gambar penuh
# Keypoint -> Feature / pixel yang menarik
# Descriptor -> 
target_descriptor = np.float32(target_descriptor)

# Best match
best_match = 0


# Main Code
for index, img in enumerate(data):
    grayscale_data = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grayscale_data = cv2.medianBlur(grayscale_data, 3)
    grayscale_data = cv2.equalizeHist(grayscale_data)
        
    img_keypoint, img_descriptor = sift.detectAndCompute(grayscale_data, None)
    image_descriptor = np.float32(img_descriptor)
    
    # Feature matching
    flann = cv2.FlannBasedMatcher(dict(algorithm=1), dict(checks=50))
    match = flann.knnMatch(target_descriptor, img_descriptor, 2)
    match_mask = [[0, 0] for _ in range(0, len(match))]
    
    current_match = 0
    
    # Lowe's Ratio
    for i, (fm, sm) in enumerate(match):
        if fm.distance < 0.7 * sm.distance:
            match_mask[i] = [1, 0]
            current_match += 1
    if best_match < current_match:
        best_match = current_match
        best_match_data = {
            'image_data': img, 
            'keypoint': img_keypoint,
            'descriptor': img_descriptor, 
            'match': match,
            'matchesmask':match_mask
        }
    

result = cv2.drawMatchesKnn(
    object,
    target_keypoint,
    best_match_data['image_data'],
    best_match_data['keypoint'],
    best_match_data['match'],
    None,
    matchesMask=best_match_data['matchesmask']
)

plt.figure()
plt.imshow(result)
plt.title('Matching image')
plt.show()