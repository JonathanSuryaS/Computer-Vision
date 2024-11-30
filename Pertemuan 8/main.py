# Image - Retrival
# Libraries
import os
import cv2
import pickle
import heapq
from scipy.spatial.distance import euclidean

image_dir = "/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 8/images"
features = [] #img name, flat histogram

for filename in os.listdir(image_dir):
    img_name = filename.split('.')[0]
    img_bgr = cv2.imread(image_dir+'/'+filename)
    if img_bgr is None:
        print(f"Error loading image")
        continue
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    hist = cv2.calcHist([img_rgb], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    normalized_hist = cv2.normalize(hist, None)
    flat_hist = normalized_hist.flatten()
    # Menjadikan 1 dimensi saja
    features.append((img_name, flat_hist))

test_image_bgr = cv2.imread("/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 8/images/Goblin-002.png")
test_image_rgb = cv2.cvtColor(test_image_bgr, cv2.COLOR_BGR2RGB)
test_hist = cv2.calcHist([test_image_rgb], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
normalized_test_hist = cv2.normalize(test_hist, None)
flat_test_hist = normalized_test_hist.flatten()

results = []
#feature -> name, hist
for name, hist in features:
    distance = euclidean(flat_test_hist, hist)
    results.append((distance, name))

sorted_result = sorted(results)

for distance, name in sorted_result:
    print(distance, name)