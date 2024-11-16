# Libraries
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Preprocessing Data
## Define PATH
PATH = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Practicum Case/Latsol 1/Dataset'
## Object image
### Load Image
object = cv2.imread(os.path.join(PATH, 'Object.jpg'))
### Preprocess Image
#### Convert to RGB format
object = cv2.