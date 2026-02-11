# CNN
# Dogs vs. Cats Classification: Custom CNN vs. Transfer Learning

This project demonstrates a complete Deep Learning workflow for image classification. It explores two different approaches: building a Convolutional Neural Network (CNN) from scratch and utilizing Transfer Learning with a pre-trained model from Keras.

## Project Overview
The goal of this task is to classify images of cats and dogs using the **TensorFlow/Keras** framework. The project highlights the efficiency of Transfer Learning compared to traditional CNN architectures when working with specific datasets.

## ⚙️ Technologies & Environment
* **Google Colab:** Used with **T4 GPU** acceleration for faster training.
* **Kaggle API:** Integrated via `kagglehub` to stream the dataset directly into the cloud environment.
* **TensorFlow & Keras:** Core libraries for building and training the neural networks.
* **Matplotlib:** Used for visualizing training/validation accuracy and loss curves.

## Dataset Details
* **Source:** [Kaggle - Dogs vs Cats Dataset](https://www.kaggle.com/datasets/salader/dogs-vs-cats)
* **Preprocessing:** * Resizing all images to $150 \times 150$ pixels.
    * Rescaling pixel values to $[0, 1]$ using `ImageDataGenerator`.
    * Splitting data into **Training (80%)** and **Validation (20%)** sets.



## Model Architectures

### 1. Custom CNN (From Scratch)
A sequential model designed to learn features from the ground up:
* **Feature Extraction:** Multiple `Conv2D` layers with `ReLU` activation.
* **Dimensionality Reduction:** `MaxPooling2D` layers to reduce spatial size.
* **Classification:** A `Flatten` layer followed by a `Dense` hidden layer (128 units).
* **Output:** A single neuron with `Sigmoid` activation for binary classification.



### 2. Transfer Learning (MobileNetV2)
Utilizing a state-of-the-art model pre-trained on the **ImageNet** dataset:
* **Base Model:** `MobileNetV2` with `include_top=False` to remove the original classifier.
* **Freezing:** The base layers were frozen (`trainable = False`) to retain pre-learned features.
* **Head:** Added a `GlobalAveragePooling2D` layer and a final `Dense` sigmoid layer.



## Performance Comparison
| Metric | Custom CNN | Transfer Learning (MobileNetV2) |
| :--- | :--- | :--- |
| **Training Time** | Slower | **Much Faster** |
| **Accuracy** | ~75% | **~96%+** |
| **Complexity** | Manual Tuning | Optimized Architecture |

## Usage
1. Open the provided `.ipynb` file in **Google Colab**.
2. Run the authentication cell with your Kaggle Credentials:
   ```python
   os.environ['KAGGLE_USERNAME'] = "your_username"
   os.environ['KAGGLE_KEY'] = "your_key"
