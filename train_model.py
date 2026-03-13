import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# Dataset path
dataset_path = "dataset/leapGestRecog"

data = []
labels = []

gesture_map = {}
label_index = 0

print("Loading dataset...")

for subject in os.listdir(dataset_path):

    subject_path = os.path.join(dataset_path, subject)

    for gesture in os.listdir(subject_path):

        gesture_path = os.path.join(subject_path, gesture)

        if gesture not in gesture_map:
            gesture_map[gesture] = label_index
            label_index += 1

        for img in os.listdir(gesture_path):

            img_path = os.path.join(gesture_path, img)

            image = cv2.imread(img_path)
            image = cv2.resize(image,(64,64))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            data.append(image)
            labels.append(gesture_map[gesture])

print("Dataset loaded successfully")

data = np.array(data)
labels = np.array(labels)

data = data.reshape(-1,64,64,1)
data = data / 255.0

labels = to_categorical(labels)

X_train,X_test,y_train,y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42
)

# CNN Model
model = Sequential()

model.add(Conv2D(32,(3,3),activation='relu',input_shape=(64,64,1)))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(128,activation='relu'))
model.add(Dense(len(gesture_map),activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training started...")

model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test,y_test)
)

loss,accuracy = model.evaluate(X_test,y_test)

print("Accuracy:",accuracy)

model.save("gesture_model.h5")

print("Model saved successfully")