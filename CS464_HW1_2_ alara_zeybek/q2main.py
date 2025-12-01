import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def drawPieChartY(file_path):
  # Load the CSV file to inspect its contents
  df = pd.read_csv(file_path)
  label_counts = df['label'].value_counts()
  # Create a pie chart
  plt.figure(figsize=(6, 6))
  plt.pie(label_counts, labels=label_counts.index, autopct='%1.1f%%', startangle=90, colors=['lightblue', 'lightgreen', 'lightcoral'])
  plt.title('Label Distribution')
  plt.show()

def q3_4_processing_y(word):
  dfx = pd.read_csv('/content/x_train.csv')
  dfy = pd.read_csv('/content/y_train.csv')
  word_count = 0 # the count of multiple included word occurence i.e. word = 'good' or 'bad'
  positif_review_word_count = 0 # the all words in positif reviews
  i = 0 # row index
  for value in dfy['label']:
    if value < 0 or value > 2: #error handling
      print(f"Error undefined label or negative occurrence #. Line {i+1}")
      break
    if value == 2: # positive reviews
      row = dfx.iloc[i]  # Access the row corresponding to the current document
      positif_review_word_count += row.sum()  # Sum all word occurrences in the row
      # Check if the word exists in the columns (assuming column names are words)
      if word in dfx.columns:
          word_count += row[word]  # Add occurrences of the specific word
    i += 1
  print(f"Process done for word = {word} , i = {i}")
  print(f"All Words in positif review set = {positif_review_word_count}")
  print(f"Word occurrence counter = {word_count}")

# -------------------------------------- QUESTION 3 PART 1 ------------------------------------------------------------------------
def load_dataset(train_data_path, train_labels_path, test_data_path, test_labels_path):
    document_features_train = np.loadtxt(train_data_path, delimiter=',', skiprows=1).astype(int)
    document_features_test = np.loadtxt(test_data_path, delimiter=',', skiprows=1).astype(int)
    labels_train = np.loadtxt(train_labels_path, delimiter=' ')
    labels_test = np.loadtxt(test_labels_path, delimiter=' ')

    feature_names_train = np.loadtxt(train_data_path, delimiter=',', max_rows=1, dtype=str)
    feature_names_test = np.loadtxt(test_data_path, delimiter=',', max_rows=1, dtype=str)

    return document_features_train, labels_train, document_features_test, labels_test, feature_names_train, feature_names_test

def calculate_feature_statistics(documents, labels, num_classes):
    # Initialize matrix to store feature frequencies per class
    feature_frequencies = np.zeros((num_classes, documents.shape[1]))

    # Calculate feature frequencies for each class
    for class_idx in range(num_classes):
        # Find documents belonging to current class
        class_docs = documents[labels == class_idx]
        # Sum features across all documents in this class
        feature_frequencies[class_idx] = np.sum(class_docs, axis=0)

    # Calculate total features per class
    total_features_per_class = np.sum(feature_frequencies, axis=1)

    # Calculate feature probabilities
    feature_probabilities = feature_frequencies / total_features_per_class[:, np.newaxis]

    # Calculate class distribution
    class_distribution = np.array([np.mean(labels == i) for i in range(num_classes)])

    return feature_probabilities, class_distribution

def predict_classes(test_documents, feature_probabilities, class_distribution):
    # Calculate log probabilities
    log_feature_probs = np.log(feature_probabilities)
    log_class_probs = np.log(class_distribution)

    document_scores = np.dot(test_documents, log_feature_probs.T) + log_class_probs

    predicted_classes = np.argmax(document_scores, axis=1)

    return predicted_classes

def evaluate_performance(true_labels, predicted_labels, num_classes):
    # Create confusion matrix
    results_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for i in range(num_classes):
        for j in range(num_classes):
            results_matrix[i, j] = np.sum((true_labels == i) & (predicted_labels == j))

    # Calculate classification accuracy
    accuracy = np.mean(predicted_labels == true_labels)

    return results_matrix, accuracy

# Main execution
if __name__ == "__main__":
#     # File paths
     train_data_path = 'x_train.csv'
     train_labels_path = 'y_train.csv'
     test_data_path = 'x_test.csv'
     test_labels_path = 'y_test.csv'
     num_classes = 3

     # Load data
     train_docs, train_labels, test_docs, test_labels, train_features, test_features = load_dataset(
         train_data_path, train_labels_path, test_data_path, test_labels_path
     )

     # Calculate statistics
     feature_probs, class_dist = calculate_feature_statistics(train_docs, train_labels, num_classes)

     # Make predictions
     predictions = predict_classes(test_docs, feature_probs, class_dist)
#     # Evaluate results
     confusion_mat, accuracy_score = evaluate_performance(test_labels, predictions, num_classes)

#     # Display results
     print("NAIVE BAYER:")
     print("\nConfusion Matrix:")
     print(confusion_mat)
     print(f"\nAccuracy: {accuracy_score:.3f}")

# ---------------------------------- QUESTION 3 PART 2 ---------------------------------------------------------

def verify_files_exist(files):
    """Verify all required files exist and print their sizes"""
    for file_path in files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        size = os.path.getsize(file_path)
        print(f"Found {file_path}: {size:,} bytes")

def load_dataset(train_data_path, train_labels_path, test_data_path, test_labels_path):
    """Load dataset with improved error handling and debugging information"""
    try:
        # First verify all files exist
        verify_files_exist([train_data_path, train_labels_path, test_data_path, test_labels_path])
        
        document_features_train = np.loadtxt(train_data_path, delimiter=',', skiprows=1).astype(int)
        labels_train = np.loadtxt(train_labels_path, delimiter=' ')
        document_features_test = np.loadtxt(test_data_path, delimiter=',', skiprows=1).astype(int)
        labels_test = np.loadtxt(test_labels_path, delimiter=' ')

        # Verify data consistency
        if len(labels_train) != document_features_train.shape[0]:
            raise ValueError(f"Training data mismatch: {document_features_train.shape[0]} samples but {len(labels_train)} labels")
        if len(labels_test) != document_features_test.shape[0]:
            raise ValueError(f"Test data mismatch: {document_features_test.shape[0]} samples but {len(labels_test)} labels")

        # Load feature names
        feature_names_train = np.loadtxt(train_data_path, delimiter=',', max_rows=1, dtype=str)
        feature_names_test = np.loadtxt(test_data_path, delimiter=',', max_rows=1, dtype=str)

        return document_features_train, labels_train, document_features_test, labels_test, feature_names_train, feature_names_test
    
    except Exception as e:
        print(f"\nError loading data: {str(e)}")
        print(f"Current working directory: {os.getcwd()}")
        raise

def calculate_smoothed_parameters(documents, labels, num_classes, alpha=1.0):
    
    # Verify we have all expected classes
    unique_labels = np.unique(labels)
    if len(unique_labels) != num_classes:
        raise ValueError(f"Expected {num_classes} classes but found {len(unique_labels)}: {unique_labels}")
    
    # Initialize matrix to store feature frequencies per class
    feature_frequencies = np.zeros((num_classes, documents.shape[1]))

    # Calculate raw feature frequencies for each class
    for class_idx in range(num_classes):
        mask = (labels == class_idx)
        class_docs = documents[mask]
        print(f"Class {class_idx}: {len(class_docs)} documents")
        feature_frequencies[class_idx] = np.sum(class_docs, axis=0)

    # Apply Dirichlet smoothing
    smoothed_frequencies = feature_frequencies + alpha
    vocabulary_size = documents.shape[1]
    total_features_per_class = np.sum(feature_frequencies, axis=1) + (alpha * vocabulary_size)
    smoothed_probabilities = smoothed_frequencies / total_features_per_class[:, np.newaxis]
    class_distribution = np.array([np.mean(labels == i) for i in range(num_classes)])

    return smoothed_probabilities, class_distribution

def predict_classes(test_documents, feature_probabilities, class_distribution, min_log_prob=-10**12):
    """Predict classes using log probabilities"""
    
    log_feature_probs = np.where(
        feature_probabilities > 0,
        np.log(feature_probabilities),
        min_log_prob
    )
    log_class_probs = np.log(class_distribution)
    document_scores = np.dot(test_documents, log_feature_probs.T) + log_class_probs
    return np.argmax(document_scores, axis=1)

def evaluate_performance(true_labels, predicted_labels, num_classes):
    """Evaluate model performance"""
    results_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for i in range(num_classes):
        for j in range(num_classes):
            results_matrix[i, j] = np.sum((true_labels == i) & (predicted_labels == j))
    accuracy = np.mean(predicted_labels == true_labels)
    return results_matrix, accuracy

if __name__ == "__main__":
    try:
        # Print current working directory
        print(f"Current working directory: {os.getcwd()}")
        
        # File paths - you might need to adjust these
        train_data_path = 'x_train.csv'  # Changed from x_test.csv
        train_labels_path = 'y_train.csv'
        test_data_path = 'x_test.csv'
        test_labels_path = 'y_test.csv'
        
        # Parameters
        num_classes = 3
        alpha = 4
        MIN_LOG_PROB = -10**12
        train_docs, train_labels, test_docs, test_labels, train_features, test_features = load_dataset(
            train_data_path, train_labels_path, test_data_path, test_labels_path
        )
        feature_probs, class_dist = calculate_smoothed_parameters(
            train_docs, train_labels, num_classes, alpha
        )
        predictions = predict_classes(test_docs, feature_probs, class_dist, MIN_LOG_PROB)
        confusion_mat, accuracy_score = evaluate_performance(test_labels, predictions, num_classes)

        print("Dirichlet:")
        print("\nResults:")
        print(f"- Using Dirichlet prior smoothing with α={alpha}")
        print("\nConfusion Matrix:")
        print(confusion_mat)
        print(f"\nAccuracy: {accuracy_score:.3f}")

    except Exception as e:
        print(f"\nError occurred: {str(e)}")
        raise
# --------------------------------------------- QUESTION 3 PART 3 ----------------------------------------------------
import numpy as np

def load_data(train_labels_path, test_labels_path, train_features_path, test_features_path):
    # Load label and feature data from specified file paths
    train_labels = np.loadtxt(train_labels_path, delimiter=' ')
    test_labels = np.loadtxt(test_labels_path, delimiter=' ')
    train_features = np.loadtxt(train_features_path, delimiter=',', skiprows=1).astype(int)
    test_features = np.loadtxt(test_features_path, delimiter=',', skiprows=1).astype(int)
    return train_labels, test_labels, train_features, test_features

def binarize_features(features):
    # Convert raw features into binary indicators (0 or 1)
    return (features > 0).astype(int)

def calculate_feature_counts(train_labels, train_features, num_categories, smoothing_factor):
    # Calculate feature counts per category with smoothing
    feature_dim = train_features.shape[1]
    category_feature_counts = np.zeros((num_categories, feature_dim))
    
    for category in range(num_categories):
        category_docs = np.where(train_labels == category)[0]
        category_feature_counts[category] = train_features[category_docs].sum(axis=0)
    
    # Apply smoothing
    category_feature_counts += smoothing_factor
    return category_feature_counts

def calculate_feature_probabilities(category_feature_counts, smoothing_factor):
    # Calculate probabilities of each feature per category
    category_totals = category_feature_counts.sum(axis=1)
    return category_feature_counts / (category_totals[:, np.newaxis] + 2 * smoothing_factor)

def calculate_category_distribution(train_labels, num_categories):
    # Calculate the distribution of categories in the training data
    return np.array([(train_labels == i).mean() for i in range(num_categories)])

def compute_log_probabilities(feature_probabilities):
    # Calculate log probabilities for feature presence
    return np.log(feature_probabilities)

def calculate_document_scores(features, log_feature_probs, category_distribution, feature_probabilities):
    # Calculate log-likelihood scores for each document across categories
    doc_scores = (np.dot(features, log_feature_probs.T) +
                  np.dot(1 - features, np.log(1 - feature_probabilities.T)))
    return doc_scores + np.log(category_distribution)

def predict_categories(doc_scores):
    # Predict categories based on highest score
    return np.argmax(doc_scores, axis=1)

def compute_confusion_matrix(true_labels, predicted_labels, num_categories):
    # Build confusion matrix to evaluate model performance
    conf_matrix = np.zeros((num_categories, num_categories), dtype=int)
    for actual_cat in range(num_categories):
        for guessed_cat in range(num_categories):
            conf_matrix[actual_cat, guessed_cat] = np.sum(
                (true_labels == actual_cat) & (predicted_labels == guessed_cat)
            )
    return conf_matrix

def calculate_accuracy(true_labels, predicted_labels):
    # Calculate overall accuracy
    return (predicted_labels == true_labels).mean()

def main():
     train_labels_path = 'y_train.csv'
     test_labels_path = 'y_test.csv'
     train_features_path = 'x_train.csv'
     test_features_path = 'x_test.csv'
    
     smoothing_factor = 1
     num_categories = 3
     train_labels, test_labels, train_features, test_features = load_data(
         train_labels_path, test_labels_path, train_features_path, test_features_path
     )
     train_features_binary = binarize_features(train_features)
     test_features_binary = binarize_features(test_features)

     # Calculate feature counts, probabilities, and category distribution
     feature_counts = calculate_feature_counts(train_labels, train_features_binary, num_categories, smoothing_factor)
     feature_probabilities = calculate_feature_probabilities(feature_counts, smoothing_factor)
     category_distribution = calculate_category_distribution(train_labels, num_categories)
    
     # Calculate document scores and predict categories
     log_feature_probs = compute_log_probabilities(feature_probabilities)
     doc_scores = calculate_document_scores(test_features_binary, log_feature_probs, category_distribution, feature_probabilities)
     category_predictions = predict_categories(doc_scores)
     confusion_matrix = compute_confusion_matrix(test_labels, category_predictions, num_categories)
     accuracy_rate = calculate_accuracy(test_labels, category_predictions)
     print("Bernoulli Naive Bayes ")
     print("Confusion Matrix:")
     print(confusion_matrix)
     print(f"Accuracy Rate: {accuracy_rate:.3f}")

 # Run the main function
if __name__ == "__main__":
     main()
