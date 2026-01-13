# Housing Price Prediction - Multimodal ML

A multimodal machine learning project that predicts housing prices by combining image features (CNNs) with structured tabular data.

## Overview

This project demonstrates advanced deep learning techniques by fusing:
- **Image Features**: Extracted using Convolutional Neural Networks (CNNs)
- **Tabular Features**: Structured data (bedrooms, bathrooms, square footage, etc.)

## Skills Demonstrated

- Multimodal Deep Learning
- Convolutional Neural Networks (CNNs)
- Feature Fusion Techniques
- Regression Modeling
- PyTorch Implementation
- Model Evaluation and Visualization

## Project Structure

```
housing-price-prediction/
├── src/
│   └── main.py              # Main training and prediction script
├── data/                     # Dataset storage (add your CSV files here)
├── models/
│   └── best_housing_model.pth  # Trained model weights
├── assets/
│   └── housing_images/       # House images dataset
├── README.md
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
cd src
python main.py
```

## Model Architecture

The model combines:
1. **CNN Feature Extractor**: Pre-trained ResNet for image feature extraction
2. **Tabular Feature Network**: Fully connected layers for structured data
3. **Fusion Layer**: Concatenates and processes combined features
4. **Regression Head**: Predicts final housing price

## Dataset

- **Images**: 1000 synthetic house images
- **Features**: Bedrooms, bathrooms, square footage, age, location score
- **Target**: House prices

## Results

Model performance metrics and visualizations are generated during training, including:
- Loss curves
- Prediction vs Actual plots
- Error distribution analysis

## Dependencies

- PyTorch
- torchvision
- pandas
- numpy
- scikit-learn
- matplotlib
- Pillow
