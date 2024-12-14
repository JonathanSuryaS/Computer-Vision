# Object Detection
# Libraries
import cv2
import os
import math
import numpy as np

train_path = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 9/images/train'
person_names = os.listdir(train_path)

face_cascade = cv2.CascadeClassifier('/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 9/haarcascade_frontalface_default.xml')

face_list = []
class_list = []

for index, person_name in enumerate(person_names):
    full_name_path = train_path + '/' + person_name
    for image_path in os.listdir(full_name_path):
        #1.jpg 2.jpg . . .
        full_image_path = full_name_path + '/' + image_path
        # image / train / felix / 1.jpg
        img_gray = cv2.imread(full_image_path, 0) # 0 tu artinya baca diformat gray
        detected_faces = face_cascade.detectMultiScale(
            img_gray,
            scaleFactor=1.2,
            minNeighbors=5,   
        )

        if len(detected_faces) < 1:
            continue

        #x, y, w, h
        # x, y 0, o start di sudut kiri atas
        # w, h sudut kanan bawah
        for face_rect in detected_faces:
            x, y, w, h = face_rect
            face_img = img_gray[y:y+w, x:x+h]

            face_list.append(face_img)
            class_list.append(index)
            #0 #1 #2


face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.train(face_list, np.array(class_list))



test_path = '/Users/jonathansurya/Documents/GitHub/Computer-Vision/Pertemuan 9/images/test'
for image_path in os.listdir(test_path):
    full_image_path = test_path + '/' + image_path
    img_bgr = cv2.imread(full_image_path)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    detected_faces = face_cascade.detectMultiScale(
        img_gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    if len(detected_faces) < 1:
        continue

    for face_rect in detected_faces:
        x, y, w, h = face_rect
        face_img = img_gray[y:y+w, x:x+h]

        # CONFIDENCE -> Result Name + Result Accuracy
        res, confidence = face_recognizer.predict(face_img)
        # res -> isi dari class list 0, 1, 2
        # Confidence -> Decimal keyakinan
        # 78.23293128 * 100 jadi 7823.93128

        confidence = math.floor(confidence * 100) / 100
        cv2.rectangle(img_bgr, (x, y), (x+w, y+h), (0, 255, 0), 1)
        
        text = person_names[res] + ' ' + str(confidence) + '%'
        # Felix 78.5%

        #Gabungin rectangle + text
        cv2.putText(img_bgr, text, (x, y-10), 
        cv2.FONT_HERSHEY_PLAIN, 1.5, 
        (255, 0, 0), 1)
        
    cv2.imshow('res', img_bgr)
    cv2.waitKey(0)

