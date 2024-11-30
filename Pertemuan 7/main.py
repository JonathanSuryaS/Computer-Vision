# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from scipy.cluster.vq import kmeans, vq


# Define global variable
train_path_list = []
train_classify = []

# Define path
image_dir = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 7/images/train'
image_list = os.listdir(image_dir)

# Load Image
for index, path in enumerate(image_list):
    subdir = os.listdir(image_dir + "/" + path)
    for image_path in subdir:
        train_path_list.append(image_dir+"/"+path+"/"+image_path)
        train_classify.append(index)


sift = cv2.SIFT_create()
descriptor_list = []
for path in train_path_list:
    try:
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Cannot load image {path}")
        _, desc = sift.detectAndCompute(image, None)
        if desc is not None:
            descriptor_list.append(desc)
    except Exception as e:
        raise ValueError(f"Skipped file {path}")

if not descriptor_list:
    raise ValueError("Descriptor list not found")

stacked_descriptor = descriptor_list[0]
for i in descriptor_list[1:]:
    stacked_descriptor = np.vstack((desc, stacked_descriptor))

stacked_descriptor = np.float32(stacked_descriptor)
centroid,_ = kmeans(stacked_descriptor, 100, 1)


im_ft = np.zeros((len(train_path_list), len(centroid)), "float32")

for i in range(0, len(train_path_list)):
    # Bag of wordings
    word, _  = vq(descriptor_list[i], centroid)

    for w in word:
        im_ft[i][w] += 1

scaler = StandardScaler().fit(im_ft)
im_ft = scaler.transform(im_ft)

svc = LinearSVC()
svc.fit(im_ft, np.array(train_classify))



test_desc_list = []
test_path = []
test_dir = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 7/images/test'
test_access = os.listdir(test_dir)

for i in test_access:
    try:
        image_path = test_dir + "/" + path
        image = cv2.imread(image_path)

        if image is None:
            raise ValueError("Cannot load image {path}")
        _, desc = sift.detectAndCompute(image, None)
        if desc is not None:
            test_path.append(image_path)
            test_desc_list.append(desc)
    except Exception as e:
        print(f"Error to load file {e}")

if len(test_desc_list) == 0 or test_desc_list is None:
    print("Descriptor is none")


test_desc_list = np.float32(np.vstack(test_desc_list))

test_ft = np.zeros(len(test_desc_list), len(centroid), "float32")

for i in range(0, len(test_desc_list)):
    word, _ = vq(test_desc_list[i], centroid)
    for w in word:
        test_ft[i][w] += i

test_ft=scaler.transform(test_ft)
result = svc.predict(test_ft)
for id, image_path in zip(result, test_path):
    print(image_path, id)