"""
Quick test script to verify the trained model works correctly
"""
import torch
import numpy as np
from main import MultimodalHousingModel, HousingDataset
from PIL import Image
import torchvision.transforms as transforms

def test_model():
    """Test the trained model with a sample prediction"""
    
    print("=" * 80)
    print("TESTING TRAINED MODEL")
    print("=" * 80)
    
    # Check if model file exists
    model_path = '../models/best_housing_model.pth'
    try:
        # Load model
        print("\n1. Loading trained model...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   Using device: {device}")
        
        # Create model architecture
        model = MultimodalHousingModel(
            tabular_input_dim=9,  # 9 tabular features
            image_feature_dim=512,
            hidden_dim=256
        ).to(device)
        
        # Load trained weights
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print("   ✓ Model loaded successfully!")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"   Model parameters: {total_params:,}")
        
        # Create sample data
        print("\n2. Creating sample house data...")
        sample_tabular = np.array([[
            4,      # bedrooms
            2,      # bathrooms  
            2500,   # sqft
            2,      # floors
            0,      # waterfront
            3,      # view
            4,      # condition
            8,      # grade
            1995,   # yr_built
        ]], dtype=np.float32)
        
        # Load or create a sample image
        image_path = '../assets/housing_images/house_0.jpg'
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        try:
            img = Image.open(image_path).convert('RGB')
        except:
            # Create dummy image if not found
            img = Image.new('RGB', (224, 224), color=(100, 150, 200))
        
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        print("   ✓ Sample data created")
        print(f"   House features: {sample_tabular[0][:3]} ...")
        
        # Make prediction
        print("\n3. Making prediction...")
        with torch.no_grad():
            tabular_tensor = torch.FloatTensor(sample_tabular).to(device)
            prediction = model(img_tensor, tabular_tensor)
            predicted_price = prediction.cpu().numpy()[0][0]
        
        # Note: This is normalized price, would need scaler to denormalize
        print(f"   ✓ Prediction successful!")
        print(f"   Normalized prediction: {predicted_price:.4f}")
        print(f"   (Actual price would require denormalization)")
        
        # Test batch prediction
        print("\n4. Testing batch prediction...")
        batch_size = 5
        tabular_batch = torch.FloatTensor(np.tile(sample_tabular, (batch_size, 1))).to(device)
        img_batch = img_tensor.repeat(batch_size, 1, 1, 1)
        
        with torch.no_grad():
            batch_predictions = model(img_batch, tabular_batch)
        
        print(f"   ✓ Batch prediction successful!")
        print(f"   Batch size: {batch_size}")
        print(f"   Output shape: {batch_predictions.shape}")
        
        print("\n" + "=" * 80)
        print("✓ ALL TESTS PASSED!")
        print("=" * 80)
        print("\nModel is ready for inference!")
        print(f"Model location: {model_path}")
        print(f"Results plot: ../results/housing_results.png")
        
        return True
        
    except FileNotFoundError:
        print(f"   ✗ Error: Model file not found at {model_path}")
        print("   Please train the model first by running: python main.py")
        return False
        
    except Exception as e:
        print(f"   ✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_model()
    exit(0 if success else 1)
