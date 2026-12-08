"""PLACEHOLDER labelled pairs for the Evaluation tab.

These 40 pairs were drafted by the developers, NOT by faculty. Replace them with
faculty-labelled pairs (upload a CSV in the Evaluation tab: title_a,title_b,label).

label = 1 -> repeat of an earlier topic (should be flagged)
label = 0 -> genuinely different topic (should pass)
"""

PAIRS = [
    # ---- label 1: reworded repeats of titles in the corpus ----
    ("Student Attendance System using Face Recognition", "Face Recognition Based Smart Attendance System", 1),
    ("Face-based Marking of Class Presence", "Face Recognition Based Smart Attendance System", 1),
    ("Detecting Sleepy Drivers with Machine Learning", "Driver Drowsiness Detection using Machine Learning", 1),
    ("Sign Language Recognition for Indian Gestures", "Indian Sign Language Detection", 1),
    ("Predicting Heart Disease with ML Algorithms", "Heart Disease Prediction System using Machine Learning Algorithms", 1),
    ("Spotting Counterfeit Banknotes with ML", "Detection of fake currency using Machine Learning Technique", 1),
    ("Blockchain-Based Online Voting for Elections", "AI Driven Decentralised Voting System using Blockchain", 1),
    ("Recognising Traffic Signs with Deep Neural Networks", "Traffic Sign Recognition using Deep Learning", 1),
    ("Automatic Grading of Descriptive Answers with AI", "Subjective Answer Evaluation System using Artificial Intelligence", 1),
    ("Identifying Plant Diseases from Leaf Photos", "Plant Disease Detection using Image Processing", 1),
    ("Estimating Crop Production Using Data Mining", "Crop Yield Prediction using Data Mining", 1),
    ("Pothole Identification with Image Processing", "Pothole Detection using Image Processing", 1),
    ("Forecasting Share Prices with Random Forests", "Stock Price Forecasting using Random Forest Algorithm", 1),
    ("Chatbot for Farmers Offering Crop and Disease Advice", "AGRIBoT - An Intelligent Chatbot for Farmer with Crop and Disease Prediction", 1),
    ("Detecting Malicious Websites from URLs using ML", "Malicious URL detection using Machine Learning", 1),
    ("Automated Checking of OMR Answer Sheets", "OMR Sheet Evaluation using Image Processing", 1),
    ("Sentiment Analysis of YouTube Comments in Many Languages", "Multilingual sentiment analysis on YouTube Comments", 1),
    ("Classifying Brain Tumours from MRI Scans with Deep Learning", "Brain Tumor Segmentation and Classification using MRI Images via Fully Convolutional Neural Networks", 1),
    ("Gesture Controlled Mouse and Keyboard", "Virtual Mouse and Keyboard", 1),
    ("Analysing Student Examination Results", "Student Result Analysis", 1),
    # ---- label 0: different topics (many are look-alikes or share a template) ----
    ("AES-based Image Encryption", "DES-based Image Encryption", 0),
    ("Face Recognition Based Smart Attendance System", "Face Recognition Based File Security System", 0),
    ("Mobile App for Time Table", "Android Based Attendance Management System", 0),
    ("Crop Yield Prediction using Machine Learning", "Heart Failure Prediction using Machine Learning", 0),
    ("Blockchain Enabled Medical Record System", "Land Registry Using Ethereum Blockchain", 0),
    ("Plant Disease Detection using Deep Learning", "Eye Disease Classification", 0),
    ("Smart Campus Navigation System", "Smart Medical Store", 0),
    ("AI Meeting Summarizer", "AI Travel Chat Bot", 0),
    ("Stock Price Forecasting using Random Forest Algorithm", "Bike Rental Prediction using Machine Learning", 0),
    ("Driver Drowsiness Detection using Machine Learning", "Credit Card Fraud Detection using Local Outlier Factor", 0),
    ("Job Portal for Placement", "Blood Bank Management", 0),
    ("Traffic Sign Recognition using Deep Learning", "Facial Expression to Emoji Conversion using Deep Learning", 0),
    ("Water-Body Identification from Remote Sensing Images", "Waste Classification using Convolutional Neural Network", 0),
    ("Resource Forecasting for Cloud Data Centers", "Secure Sharing of Personal Health Records", 0),
    ("WhatsApp Chat Analysis using Machine Learning", "Emotion Chat Bot", 0),
    ("Elderly Care App", "Land Registry Using Ethereum Blockchain", 0),
    ("Cafe Management System", "Staff Scheduling", 0),
    ("Image Inpainting Using AI", "Food Label Analysis using Computer Vision and OCR", 0),
    ("Deepfake Video Detection", "Sleep Apnea Detection using ECG signals", 0),
    ("Online Fund Raiser Using Blockchain", "Crypto Exchange Platform using Blockchain Technology", 0),
]
