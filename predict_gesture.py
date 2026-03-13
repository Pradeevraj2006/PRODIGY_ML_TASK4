import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import numpy as np
from tensorflow.keras.models import load_model

gestures = [
"palm","l","fist","fist_moved","thumb",
"index","ok","palm_moved","c","down"
]

model = load_model("gesture_model.h5", compile=False)

img = cv2.imread("test.jpg")

img = cv2.resize(img,(64,64))
img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

img = img.reshape(1,64,64,1)/255.0

prediction = model.predict(img)

gesture_index = np.argmax(prediction)

print("Predicted Gesture:", gestures[gesture_index])