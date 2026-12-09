# Deep Learning and Computer Vision Experiments

This repository contains a Jupyter Notebook (`Exam.ipynb`) with
practical experiments covering deep learning, computer vision,
time-series forecasting, and transformer-based natural language
processing (NLP).

## Project Overview

The notebook brings together several machine learning tasks:

1.  **Artificial Neural Network (ANN) -- Wine Classification**
    -   Uses the Scikit-learn Wine Recognition dataset.
    -   Explores the dataset, checks missing values, and visualizes
        class distribution.
    -   Splits the data into training and testing sets, applies
        `StandardScaler`, and one-hot encodes the labels.
    -   Builds and trains a feed-forward neural network using
        TensorFlow/Keras.
    -   Evaluates the model with accuracy, a classification report, and
        a confusion matrix.
    -   Saves the trained model as `ann_wine_model.h5`.
2.  **Computer Vision with OpenCV**
    -   Loads sample images from `scikit-image` and optionally loads a
        user image (`my_image.jpg`).
    -   Resizes images and performs HSV color conversion and color
        masking.
    -   Demonstrates morphological operations (erosion and dilation) and
        Sobel edge detection.
    -   Uses a Haar Cascade classifier for face detection.
    -   Saves a visual summary grid to `outputs/summary_grid.png`.
3.  **Convolutional Neural Network (CNN) -- Handwritten Digit
    Classification**
    -   Loads the MNIST handwritten-digit dataset and uses a subset of
        20,000 training images and 4,000 test images.
    -   Normalizes image pixels and prepares labels for multi-class
        classification.
    -   Builds a CNN with convolution, max-pooling, flattening, and
        dense layers.
    -   Trains the CNN and an ANN baseline, and plots
        training/validation metrics.
    -   Visualizes predictions, incorrect predictions, and CNN feature
        maps.
    -   Saves the CNN as `cnn_mnist_model.h5`.
4.  **GRU -- Daily Temperature Forecasting**
    -   Loads the daily minimum temperature dataset from an online CSV
        source.
    -   Cleans missing or non-numeric temperature values.
    -   Uses an 80/20 chronological train-test split and a 30-day
        look-back window.
    -   Trains a GRU recurrent neural network to predict the next
        temperature value.
    -   Compares GRU predictions with a naïve baseline using RMSE and
        MAE.
    -   Saves the model as `rnn_temperature_model.h5`.
5.  **Transformers and NLP**
    -   Uses Hugging Face pipelines and pretrained
        DistilBERT/DistilGPT-2 models.
    -   Demonstrates masked-word prediction with
        `distilbert-base-uncased`.
    -   Performs extractive question answering on short paragraphs about
        India with `distilbert-base-cased-distilled-squad`.
    -   Includes an intentionally unanswerable question to examine model
        behavior.
    -   Demonstrates text generation with `distilgpt2` and compares
        different temperature settings.
6.  **Results Summary**
    -   Creates a summary table of the notebook's reported experiment
        results.
    -   Exports the summary to `outputs/results_summary.csv`.

## Technologies and Libraries

-   Python
-   Jupyter Notebook
-   TensorFlow / Keras
-   PyTorch
-   Hugging Face Transformers
-   NumPy and Pandas
-   Matplotlib and Seaborn
-   Scikit-learn
-   OpenCV
-   scikit-image


### 1. Clone the repository

``` bash
git clone https://github.com/<your-username>/<your-repository-name>.git
cd <your-repository-name>
```

Replace the placeholders with your GitHub username and repository name.

### 2. Create and activate a virtual environment (recommended)

**macOS / Linux**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

``` bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install the required libraries

``` bash
python -m pip install --upgrade pip
python -m pip install jupyter numpy pandas matplotlib seaborn scikit-learn tensorflow opencv-python scikit-image transformers torch
```

TensorFlow and PyTorch installation compatibility can depend on your
operating system, Python version, and hardware. If installation fails,
follow the official installation instructions for the relevant
framework.

### 4. Launch Jupyter Notebook

``` bash
jupyter notebook
```

Open `Exam.ipynb` in the Jupyter interface.

## Author

**Your Name**

 Aesha Makrubiya
 
