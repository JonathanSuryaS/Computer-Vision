# Libraries
import os
import cv2
import math
import numpy as np

# Paths 
train_path = r"C:\Users\user\Documents\GitHub\Computer-Vision\Pertemuan 9\images\train"
test_path = r"C:\Users\user\Documents\GitHub\Computer-Vision\Pertemuan 9\images\test"
model_path = r"C:\Users\user\Documents\GitHub\Computer-Vision\Pertemuan 9\haarcascade_frontalface_default.xml"

# Face list / peson names
person_names = os.listdir(train_path)

# Face Detection
def face_detection(face_cascade):
    for image_path in os.listdir(test_path):
        full_image_path = os.path.join(test_path, image_path)
        img_bgr = cv2.imread(full_image_path)
        if img_bgr is None:
            continue
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        detected_face = face_cascade.detectMultiScale(
            img_gray,
            scaleFactor = 1.2,
            minNeighbors = 5
        )
        
        for face_rect in detected_face:
            x, y, w, h = face_rect
            cv2.rectangle(img_bgr, (x, y), (x+w, y+h), (0, 255, 0), 1)
        
        cv2.imshow('Detected Face', img_bgr)
        cv2.waitKey(0)
    cv2.destroyAllWindows()

# Face Recognizer
def face_recognition(face_cascade):
    face_list = []
    class_list = []
    
    for idx, person_name in enumerate(os.listdir(train_path)):
        full_name_path = os.path.join(train_path, person_name)
        for image_path in os.listdir(full_name_path):
            full_image_path = os.path.join(full_name_path, image_path)
            img = cv2.imread(full_image_path, 0)
            detected_face = face_cascade.detectMultiScale(
                img,
                scaleFactor = 1.2,
                minNeighbors = 5
            )
            
            if len(detected_face) < 1: 
                continue
            
            for x, y, w, h in detected_face:
                face_img = img[y:y+h, x:x+w]
                face_list.append(face_img)
                class_list.append(idx)
    
    # Train model
    face_recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_recognizer.train(face_list, np.array(class_list))
    
    # Testing Phase
    for image_path in os.listdir(test_path):
        full_image_path = os.path.join(test_path, image_path)
        img_bgr = cv2.imread(full_image_path)
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        detected_face = face_cascade.detectMultiScale(
            img_gray,
            scaleFactor = 1.2,
            minNeighbors = 5
        )
        
        if len(detected_face) < 1:
            continue
        
        for x, y, w, h in detected_face:
            face_img = img_gray[y:y+h, x:x+h]
            res, confidence = face_recognizer.predict(face_img)
            confidence = math.floor(confidence*100)/100
            cv2.rectangle(img_bgr, (x, y), (x+w, y+h), (0, 255, 0), 1)
            text = person_names[res] + ' ' + str(confidence) + '%'
            cv2.putText(img_bgr, text, (x, y-10), cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 0, 0), 1)
        
        face_recognizer.save('model.yml')
        cv2.imshow(person_names[res], img_bgr)
        cv2.waitKey(0)
    cv2.destroyAllWindows()
  

def main_menu():
    face_cascade = cv2.CascadeClassifier(model_path)
    while True:
        print("""
              |----------------------------------------|
              |           Face Detection System        |
              |----------------------------------------|
              | 1. Detect Face in test dataset         |
              | 2. Recognize Face in test dataset      |
              | 3. Exit                                |
              |----------------------------------------|
              """)
        
        choice = input("Please choose the option below: ")
        if choice == '1':
            face_detection(face_cascade)
        elif choice == '2':
            face_recognition(face_cascade)
        elif choice == '3':
            break
        else:
            print("Please input the given option only")


if __name__ == "__main__":
    main_menu()