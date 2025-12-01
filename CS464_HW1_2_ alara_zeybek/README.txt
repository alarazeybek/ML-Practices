Overview:
IMPORTANT NOTE: The original code was written in Google Collab and when I implement it as q2main.py I simply copy and paste the code blocks. Therefore there are multiple main etc. but no problem on working.
This repository contains Python code for implementing and comparing different Naive Bayes classifiers: Multinomial and Bernoulli Naive Bayes with additive smoothing and Laplace smoothing. The classifiers are trained and evaluated on text-based datasets. It also includes utilities for loading and processing datasets, calculating feature probabilities, and assessing model performance.

Requirements:
Python 3.x
Required Libraries:
pandas
numpy
matplotlib
os
You can install the required libraries by running:
pip install pandas numpy matplotlib

Directory Structure:
x_train.csv, y_train.csv, x_test.csv, y_test.csv: Training and testing datasets for features and labels.
main_script.py: Main script to run the program.
README.txt: Instructions on running the program (this file).
Execution Instructions:
Set Up and Run the Program: To run the script, use the following terminal command:

python q2main.py
Default Parameters:

Training Data Path: 'x_train.csv'
Training Labels Path: 'y_train.csv'
Test Data Path: 'x_test.csv'
Test Labels Path: 'y_test.csv'
Smoothing Factor (α): Default value is 1
Classes: Default is 3

File Descriptions:

drawPieChartY(file_path): Generates a pie chart showing label distribution in the specified dataset.
q3_4_processing_y(word): Processes specified word occurrences in positive reviews from x_train.csv and y_train.csv.
Program Flow:
The script first verifies the required files and loads the datasets.
It calculates feature probabilities and class distributions using additive smoothing with specified values for the smoothing factor.
The program then computes document scores, makes predictions, and evaluates performance.
Outputs include the confusion matrix and accuracy rate, which are printed in the terminal.

Outputs and Reading the Results:
Confusion Matrix: Displays in the terminal, showing the distribution of predicted vs. actual labels for each class.
Accuracy: Also displayed in the terminal, indicating the model's performance.