# Hand Gesture Recognition using CNN

## Project Overview

This project implements a **Hand Gesture Recognition System** using a **Convolutional Neural Network (CNN)**.
The model is trained to recognize different hand gestures from images and classify them into predefined gesture categories.

This project was developed as part of my **Machine Learning Internship at Prodigy InfoTech**.

## Objective

The objective of this project is to build a deep learning model that can automatically recognize hand gestures from images using computer vision and machine learning techniques.

Hand gesture recognition has applications in:

1.Human–Computer Interaction
2.Sign Language Recognition
3.Virtual Reality and Gaming
4.Smart Home Control
5.Touchless Interfaces

## Dataset

The project uses the **LeapGestRecog Hand Gesture Dataset**.

Dataset Features:

1.Multiple hand gesture categories
2.Thousands of labeled images
3.Different lighting conditions
4.Various hand orientations

Dataset Source: Kaggle

## Technologies Used

1.Python
2.TensorFlow / Keras
3.OpenCV
4.NumPy
5.Matplotlib
6.Scikit-learn

## Project Structure

Hand-Gesture-Recognition-CNN

dataset/
└── leapGestRecog/

train_model.py → Trains the CNN model
predict_gesture.py → Predicts gesture from image
gesture_model.h5 → Saved trained model
test.jpg → Sample test image
requirements.txt → Project dependencies
README.md → Project documentation

## How to Run the Project

### 1️ Train the Model

python train_model.py

This will train the CNN model and save the trained model as:

gesture_model.h5

### 2️ Predict Gesture from Image

python predict_gesture.py

The program will load the trained model and predict the gesture from the input image.

Example Output:

Predicted Gesture: fist

## Results

The trained model successfully recognizes hand gestures from the dataset images and predicts the corresponding gesture class.

The model demonstrates good accuracy for gesture classification.

## Future Improvements

Possible improvements for this project include:

1.Real-time gesture recognition using webcam
2.Improve accuracy with deeper CNN architectures
3.Implement gesture-based system control
4.Deploy the model as a web application
5.Mobile app integration

## Example Output

Input Image → Hand Gesture Image
Output → Predicted Gesture (e.g., fist, palm, thumbs up)

## Author

Pradeevraj M
B.Tech Artificial Intelligence and Machine Learning
IFET College of Engineering

Machine Learning Intern at Prodigy InfoTech

## Acknowledgment

Special thanks to **Prodigy InfoTech** for providing the opportunity to work on real-world Machine Learning projects as part of the internship program.
