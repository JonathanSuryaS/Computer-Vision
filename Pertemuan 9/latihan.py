# Libraries
import os
import cv2
import math
import numpy as np

# Models
face_cascade = cv2.CascadeClassifier('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 9/haarcascade_frontalface_default.xml')

# Global Variable
train_path = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 9/images/train'
test_path = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 9/images/test'
person_names = os.listdir(train_path)
face_list = []
class_list = []


# Train
for index, person_name in enumerate(person_names):
    full_name_path = train_path + '/' + person_name
    for image_path in os.listdir(full_name_path):
        full_img_path = full_name_path + '/' + image_path
        img_gray = cv2.imread(full_img_path, 0)
        
        detected_face = face_cascade.detectMultiScale(
            img_gray,
            scaleFactor=1.2,
            minNeighbors=5
        )

        if len(detected_face) < 1:
            continue

        for face_rect in detected_face:
            x, y, w, h = face_rect
            face_img = img_gray[y:y+w, x:x+h]
            face_list.append(face_img)
            class_list.append(index)

face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.train(face_list, np.array(class_list))


# Test
for image_path in os.listdir(test_path):
    full_img_path = test_path + '/' + image_path
    img_bgr = cv2.imread(full_img_path)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    detected_face = face_cascade.detectMultiScale(
        img_gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    for face_rect in detected_face:
        x, y, w, h = face_rect
        face_img = img_gray[y:y+w, x:x+h]

        res, confidence = face_recognizer.predict(face_img)
        confidence = math.floor(confidence*100)/100
        cv2.rectangle(img_bgr, (x, y), (x+w, y+h), (255, 0, 0), 1)  

        text = person_names[res] + ' ' + str(confidence) + '%'
        cv2.putText(img_bgr, text, (x, y-10), cv2.FONT_HERSHEY_PLAIN,
        1.5, (0, 255, 0), 1)
    
    cv2.imshow('res', img_bgr)
    cv2.waitKey(0)