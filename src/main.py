"""
Multimodal ML - Housing Price Prediction Using Images + Tabular Data

This script implements a multimodal machine learning model that predicts
housing prices by combining:
1. Image features extracted using CNNs
2. Structured/tabular features (bedrooms, bathrooms, sqft, etc.)

Skills demonstrated:
- Convolutional Neural Networks (CNNs)
- Multimodal learning
- Feature fusion
- Regression modeling and evaluation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')


# ========================== Data Loading & Preprocessing ==========================

class HousingDataset(Dataset):
    """Custom Dataset for multimodal housing data (images + tabular)"""
    
    def __init__(self, tabular_data, image_paths, labels, transform=None):
        """
        Args:
            tabular_data: numpy array of structured features
            image_paths: list of paths to house images
            labels: numpy array of target prices
            transform: image transformations
        """
        self.tabular_data = torch.FloatTensor(tabular_data)
        self.image_paths = image_paths
        self.labels = torch.FloatTensor(labels)
        self.transform = transform
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # Load tabular features
        tabular = self.tabular_data[idx]
        
        # Load and transform image
        try:
            image = Image.open(self.image_paths[idx]).convert('RGB')
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            # If image loading fails, create a blank image
            print(f"Warning: Could not load image {self.image_paths[idx]}: {e}")
            image = torch.zeros((3, 224, 224))
        
        label = self.labels[idx]
        
        return image, tabular, label


def create_synthetic_dataset(num_samples=1000, save_images=False):
    """
    Create a synthetic housing dataset for demonstration purposes
    
    Args:
        num_samples: number of samples to generate
        save_images: whether to save synthetic images to disk
    
    Returns:
        DataFrame with tabular features and image paths
    """
    np.random.seed(42)
    
    # Generate tabular features
    data = {
        'bedrooms': np.random.randint(1, 6, num_samples),
        'bathrooms': np.random.randint(1, 4, num_samples),
        'sqft': np.random.randint(800, 5000, num_samples),
        'floors': np.random.randint(1, 4, num_samples),
        'waterfront': np.random.choice([0, 1], num_samples, p=[0.9, 0.1]),
        'view': np.random.randint(0, 5, num_samples),
        'condition': np.random.randint(1, 6, num_samples),
        'grade': np.random.randint(4, 13, num_samples),
        'yr_built': np.random.randint(1950, 2020, num_samples),
        'lat': np.random.uniform(47.0, 48.0, num_samples),
        'long': np.random.uniform(-122.5, -121.5, num_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Generate prices based on features (realistic formula)
    base_price = 100000
    df['price'] = (
        base_price +
        df['bedrooms'] * 50000 +
        df['bathrooms'] * 40000 +
        df['sqft'] * 200 +
        df['floors'] * 30000 +
        df['waterfront'] * 500000 +
        df['view'] * 20000 +
        df['condition'] * 15000 +
        df['grade'] * 40000 +
        (2020 - df['yr_built']) * -1000 +
        np.random.normal(0, 50000, num_samples)  # Add noise
    )
    
    # Ensure positive prices
    df['price'] = df['price'].clip(lower=100000)
    
    # Create image directory
    image_dir = '../assets/housing_images'
    if save_images and not os.path.exists(image_dir):
        os.makedirs(image_dir)
    
    # Generate synthetic images or paths
    image_paths = []
    for i in range(num_samples):
        image_path = os.path.join(image_dir, f'house_{i}.jpg')
        image_paths.append(image_path)
        
        if save_images:
            # Create a simple synthetic image based on features
            # This creates colored images that correlate with house features
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            
            # Color intensity based on price range
            price_norm = (df.loc[i, 'price'] - df['price'].min()) / (df['price'].max() - df['price'].min())
            
            # Red channel: bedrooms
            img[:, :, 0] = int(df.loc[i, 'bedrooms'] * 40)
            # Green channel: sqft normalized
            img[:, :, 1] = int((df.loc[i, 'sqft'] / 5000) * 200)
            # Blue channel: grade
            img[:, :, 2] = int(df.loc[i, 'grade'] * 20)
            
            # Add some patterns to make it more interesting
            for j in range(df.loc[i, 'bedrooms']):
                img[j*40:(j+1)*40, :, :] = 255
            
            Image.fromarray(img).save(image_path)
    
    df['image_path'] = image_paths
    
    return df


def load_real_dataset(csv_path, image_dir):
    """
    Load a real housing dataset
    
    Args:
        csv_path: path to CSV file with tabular data
        image_dir: directory containing house images
    
    Returns:
        DataFrame with tabular features and image paths
    """
    df = pd.read_csv(csv_path)
    
    # Assuming image filenames match house IDs or indices
    image_paths = []
    for idx in range(len(df)):
        # Modify this logic based on your dataset structure
        image_path = os.path.join(image_dir, f'house_{idx}.jpg')
        if not os.path.exists(image_path):
            # Try other common formats
            for ext in ['.png', '.jpeg', '.JPG', '.PNG']:
                alt_path = os.path.join(image_dir, f'house_{idx}{ext}')
                if os.path.exists(alt_path):
                    image_path = alt_path
                    break
        image_paths.append(image_path)
    
    df['image_path'] = image_paths
    
    return df


# ========================== CNN for Image Feature Extraction ==========================

class ImageFeatureExtractor(nn.Module):
    """CNN-based image feature extractor using pre-trained ResNet"""
    
    def __init__(self, pretrained=True, feature_dim=512):
        super(ImageFeatureExtractor, self).__init__()
        
        # Load pre-trained ResNet18
        resnet = models.resnet18(pretrained=pretrained)
        
        # Remove the final fully connected layer
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        
        # Add a custom FC layer to get desired feature dimension
        self.fc = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
    def forward(self, x):
        """
        Extract features from images
        
        Args:
            x: batch of images (batch_size, 3, 224, 224)
        
        Returns:
            feature vectors (batch_size, feature_dim)
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc(x)
        return x


# ========================== Multimodal Fusion Model ==========================

class MultimodalHousingModel(nn.Module):
    """
    Multimodal model that combines image features and tabular features
    for housing price prediction
    """
    
    def __init__(self, tabular_input_dim, image_feature_dim=512, hidden_dim=256):
        super(MultimodalHousingModel, self).__init__()
        
        # Image feature extractor
        self.image_encoder = ImageFeatureExtractor(
            pretrained=True,
            feature_dim=image_feature_dim
        )
        
        # Tabular feature processor
        self.tabular_encoder = nn.Sequential(
            nn.Linear(tabular_input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Fusion layer - combines both modalities
        fusion_input_dim = image_feature_dim + (hidden_dim // 2)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1)  # Output: predicted price
        )
        
    def forward(self, images, tabular):
        """
        Forward pass through the multimodal model
        
        Args:
            images: batch of images (batch_size, 3, 224, 224)
            tabular: batch of tabular features (batch_size, num_features)
        
        Returns:
            predicted prices (batch_size, 1)
        """
        # Extract image features
        image_features = self.image_encoder(images)
        
        # Process tabular features
        tabular_features = self.tabular_encoder(tabular)
        
        # Concatenate features from both modalities
        combined = torch.cat([image_features, tabular_features], dim=1)
        
        # Final prediction
        output = self.fusion(combined)
        
        return output


# ========================== Training and Evaluation ==========================

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    for images, tabular, labels in dataloader:
        images = images.to(device)
        tabular = tabular.to(device)
        labels = labels.to(device).unsqueeze(1)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images, tabular)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    """Evaluate the model and calculate MAE and RMSE"""
    model.eval()
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for images, tabular, labels in dataloader:
            images = images.to(device)
            tabular = tabular.to(device)
            labels = labels.to(device)
            
            outputs = model(images, tabular)
            
            predictions.extend(outputs.cpu().numpy())
            actuals.extend(labels.cpu().numpy())
    
    predictions = np.array(predictions).flatten()
    actuals = np.array(actuals).flatten()
    
    # Calculate metrics
    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mse = mean_squared_error(actuals, predictions)
    
    return mae, rmse, mse, predictions, actuals


def plot_results(train_losses, val_maes, predictions, actuals, save_path='housing_results.png'):
    """Plot training results and predictions"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Training loss
    axes[0].plot(train_losses, label='Training Loss', color='blue', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training Loss over Epochs', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Validation MAE
    axes[1].plot(val_maes, label='Validation MAE', color='orange', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title('Validation MAE over Epochs', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Predictions vs Actuals
    axes[2].scatter(actuals, predictions, alpha=0.5, s=20)
    axes[2].plot([actuals.min(), actuals.max()], 
                 [actuals.min(), actuals.max()], 
                 'r--', linewidth=2, label='Perfect Prediction')
    axes[2].set_xlabel('Actual Price', fontsize=12)
    axes[2].set_ylabel('Predicted Price', fontsize=12)
    axes[2].set_title('Predictions vs Actual Prices', fontsize=14, fontweight='bold')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nResults plot saved to: {save_path}")
    plt.show()


# ========================== Main Training Pipeline ==========================

def main():
    """Main function to run the multimodal housing price prediction"""
    
    print("=" * 80)
    print("MULTIMODAL HOUSING PRICE PREDICTION")
    print("Using Images + Tabular Data")
    print("=" * 80)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # ========== 1. Data Loading ==========
    print("\n" + "-" * 80)
    print("STEP 1: Loading Dataset")
    print("-" * 80)
    
    # Option 1: Use synthetic dataset (for demonstration)
    print("Creating synthetic housing dataset...")
    df = create_synthetic_dataset(num_samples=1000, save_images=True)
    
    # Option 2: Use real dataset (uncomment and modify paths)
    # df = load_real_dataset('housing_data.csv', 'housing_images/')
    
    print(f"Dataset loaded: {len(df)} samples")
    print(f"\nDataset preview:")
    print(df.head())
    print(f"\nPrice statistics:")
    print(df['price'].describe())
    
    # ========== 2. Data Preprocessing ==========
    print("\n" + "-" * 80)
    print("STEP 2: Preprocessing Data")
    print("-" * 80)
    
    # Select tabular features
    feature_columns = ['bedrooms', 'bathrooms', 'sqft', 'floors', 
                      'waterfront', 'view', 'condition', 'grade', 'yr_built']
    
    X_tabular = df[feature_columns].values
    y = df['price'].values
    image_paths = df['image_path'].values
    
    # Split data
    X_tab_train, X_tab_test, y_train, y_test, img_train, img_test = train_test_split(
        X_tabular, y, image_paths, test_size=0.2, random_state=42
    )
    
    X_tab_train, X_tab_val, y_train, y_val, img_train, img_val = train_test_split(
        X_tab_train, y_train, img_train, test_size=0.2, random_state=42
    )
    
    print(f"Training samples: {len(X_tab_train)}")
    print(f"Validation samples: {len(X_tab_val)}")
    print(f"Test samples: {len(X_tab_test)}")
    
    # Normalize tabular features
    scaler = StandardScaler()
    X_tab_train_scaled = scaler.fit_transform(X_tab_train)
    X_tab_val_scaled = scaler.transform(X_tab_val)
    X_tab_test_scaled = scaler.transform(X_tab_test)
    
    # Normalize labels (prices) for better training
    price_scaler = StandardScaler()
    y_train_scaled = price_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = price_scaler.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = price_scaler.transform(y_test.reshape(-1, 1)).flatten()
    
    # Image transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets and dataloaders
    train_dataset = HousingDataset(X_tab_train_scaled, img_train, y_train_scaled, transform)
    val_dataset = HousingDataset(X_tab_val_scaled, img_val, y_val_scaled, transform)
    test_dataset = HousingDataset(X_tab_test_scaled, img_test, y_test_scaled, transform)
    
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print("Data preprocessing completed!")
    
    # ========== 3. Model Creation ==========
    print("\n" + "-" * 80)
    print("STEP 3: Creating Multimodal Model")
    print("-" * 80)
    
    model = MultimodalHousingModel(
        tabular_input_dim=X_tab_train_scaled.shape[1],
        image_feature_dim=512,
        hidden_dim=256
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model created successfully!")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"\nModel architecture:")
    print(model)
    
    # ========== 4. Training Setup ==========
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                      factor=0.5, patience=5)
    
    # ========== 5. Training ==========
    print("\n" + "-" * 80)
    print("STEP 4: Training Model")
    print("-" * 80)
    
    num_epochs = 30
    train_losses = []
    val_maes = []
    best_val_mae = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        
        # Validate
        val_mae, val_rmse, val_mse, _, _ = evaluate(model, val_loader, device)
        
        # Denormalize metrics for interpretability
        val_mae_real = val_mae * price_scaler.scale_[0]
        val_rmse_real = val_rmse * price_scaler.scale_[0]
        
        val_maes.append(val_mae_real)
        
        # Learning rate scheduling
        scheduler.step(val_mae)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] - "
              f"Train Loss: {train_loss:.4f} | "
              f"Val MAE: ${val_mae_real:,.2f} | "
              f"Val RMSE: ${val_rmse_real:,.2f}")
        
        # Early stopping
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), '../models/best_housing_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
    
    # ========== 6. Evaluation ==========
    print("\n" + "-" * 80)
    print("STEP 5: Final Evaluation on Test Set")
    print("-" * 80)
    
    # Load best model
    model.load_state_dict(torch.load('../models/best_housing_model.pth'))
    
    # Evaluate on test set
    test_mae, test_rmse, test_mse, test_predictions, test_actuals = evaluate(
        model, test_loader, device
    )
    
    # Denormalize predictions and actuals
    test_predictions_real = price_scaler.inverse_transform(
        test_predictions.reshape(-1, 1)
    ).flatten()
    test_actuals_real = price_scaler.inverse_transform(
        test_actuals.reshape(-1, 1)
    ).flatten()
    
    # Calculate real-scale metrics
    test_mae_real = mean_absolute_error(test_actuals_real, test_predictions_real)
    test_rmse_real = np.sqrt(mean_squared_error(test_actuals_real, test_predictions_real))
    
    # Calculate additional metrics
    mape = np.mean(np.abs((test_actuals_real - test_predictions_real) / test_actuals_real)) * 100
    r2 = 1 - (np.sum((test_actuals_real - test_predictions_real) ** 2) / 
              np.sum((test_actuals_real - test_actuals_real.mean()) ** 2))
    
    print("\n" + "=" * 80)
    print("FINAL TEST RESULTS")
    print("=" * 80)
    print(f"Mean Absolute Error (MAE): ${test_mae_real:,.2f}")
    print(f"Root Mean Squared Error (RMSE): ${test_rmse_real:,.2f}")
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    print(f"R² Score: {r2:.4f}")
    print("=" * 80)
    
    # Show some predictions
    print("\nSample Predictions:")
    print("-" * 80)
    print(f"{'Actual Price':<20} {'Predicted Price':<20} {'Error':<15}")
    print("-" * 80)
    for i in range(min(10, len(test_actuals_real))):
        actual = test_actuals_real[i]
        predicted = test_predictions_real[i]
        error = abs(actual - predicted)
        print(f"${actual:>18,.2f} ${predicted:>18,.2f} ${error:>13,.2f}")
    
    # ========== 7. Visualization ==========
    print("\n" + "-" * 80)
    print("STEP 6: Creating Visualizations")
    print("-" * 80)
    
    plot_results(train_losses, val_maes, test_predictions_real, 
                test_actuals_real, save_path='../results/housing_results.png')
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETED!")
    print("=" * 80)
    print(f"Best model saved to: ../models/best_housing_model.pth")
    print(f"Results plot saved to: ../results/housing_results.png")
    
    return model, test_mae_real, test_rmse_real


if __name__ == "__main__":
    model, mae, rmse = main()
