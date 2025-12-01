
This README explains how to run the provided code files (`pca.ipynb` and `lr.ipynb`) to perform 
Principal Component Analysis (PCA) and Logistic Regression (LR).

## Prerequisites
1. **Python**: Ensure Python 3.x is installed on your machine.
2. **Dependencies**: Install the necessary Python libraries. You can do this using pip:
   ```
   pip install numpy matplotlib pandas
   ```
   If you are using Jupyter Notebook, ensure that the required libraries are installed in the notebook environment.
   (pandas is for Q2.5, last cell of lr.ipynb)

3. **Dataset**: Ensure you have the necessary datasets:
   - For PCA: StyleGAN fake faces dataset, processed into `Xi` matrices for Red, Green, and Blue channels.
   Its directory in the code is called 'resized_images'. Please check: image_dir = "resized_images" # Directory
   - For Logistic Regression: Fashion MNIST dataset (training and test files).
   Its directory in the code is called 'mnist'. Please check:
        data_path = "mnist"  # Change this to your dataset path
        X_train_full = read_pixels(f"{data_path}/train-images-idx3-ubyte")
        y_train_full = read_labels(f"{data_path}/train-labels-idx1-ubyte")
        X_test = read_pixels(f"{data_path}/t10k-images-idx3-ubyte")
        y_test = read_labels(f"{data_path}/t10k-labels-idx1-ubyte")

## Files
- `pca.ipynb`: Contains the implementation for PCA analysis.
- `lr.ipynb`: Contains the implementation for Logistic Regression.

## Running the Notebooks
### 1. Running PCA (pca.ipynb)
   - Open `pca.ipynb` in Jupyter Notebook.
   - Execute the cells sequentially.
   - Ensure you update the file paths to point to your StyleGAN dataset, if required.

### 3. Running Logistic Regression (lr.ipynb)
   - Open `lr.ipynb` in Jupyter Notebook.
   - Execute the cells sequentially.
   - Ensure you update the file paths to point to your Fashion MNIST dataset, if required.


