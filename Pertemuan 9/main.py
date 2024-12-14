import cv2
import os
import numpy as np
import math

# Paths
train_path = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 9/images/train'
test_path = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 9/images/test'
cascade_path = "/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 9/haarcascade_frontalface_default.xml"

# Load Haar Cascade
cascade = cv2.CascadeClassifier(cascade_path)

# Prepare training data
face_list = []
class_list = []
person_folder = os.listdir(train_path)

for index, person in enumerate(person_folder):
    train_folder = os.path.join(train_path, person)

    for image_name in os.listdir(train_folder):
        image_path = os.path.join(train_folder, image_name)

        # Read image in grayscale
        img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            continue

        # Detect faces
        detected_faces = cascade.detectMultiScale(img_gray, scaleFactor=1.2, minNeighbors=5)

        if len(detected_faces) == 0:
            continue

        for face_rect in detected_faces:
            x, y, w, h = face_rect
            face_img = img_gray[y:y + h, x:x + w]
            face_list.append(face_img)
            class_list.append(index)

# Train face recognizer
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.train(face_list, np.array(class_list))

# Test face recognition
for image_name in os.listdir(test_path):
    image_path = os.path.join(test_path, image_name)

    # Read and preprocess test image
    test_img = cv2.imread(image_path)
    if test_img is None:
        continue

    test_grayimg = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)

    # Detect faces in the test image
    detected_faces = cascade.detectMultiScale(test_grayimg, scaleFactor=1.2, minNeighbors=5)

    for face_rect in detected_faces:
        x, y, w, h = face_rect
        face_img = test_grayimg[y:y + h, x:x + w]

        # Predict using the recognizer
        res, confidence = face_recognizer.predict(face_img)

        # Annotate the image
        label = f"{person_folder[res]} ({confidence:.2f}%)"
        cv2.rectangle(test_img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(test_img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Display the result
    cv2.imshow("Face Recognition", test_img)
    cv2.waitKey(0)

cv2.destroyAllWindows()
