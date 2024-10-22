# Libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image with open cv
img = cv2.imread('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Practicum 1/flowers.jpg')

img[1:150, 1:100] = [150, 150, 150]
img[1:150, 100:200] = [0, 0, 0]
img[1:150, 200:300] = [255, 255, 255]

img[150:, 1:300, 2] = 0 
img[1:550, 300:650, 1] = 0
img[150:, 650: , 0] = 0

# Show image using format BGR
cv2.imshow('Flowers', img)
cv2.waitKey(0)