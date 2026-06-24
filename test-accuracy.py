import torch
import torchvision
import torchvision.transforms as transforms
from model import SimpleCNN

def evaluate_accuracy():
    # 1. Standardize the incoming test data exactly like the training setup
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Load the dedicated 10,000 image validation test set
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False)

    # 2. Instantiate and load the saved network brain weights
    model = SimpleCNN()
    try:
        model.load_state_dict(torch.load('cnn_weights.pth', weights_only=True))
    except FileNotFoundError:
        print("Error: Train the model first to generate 'cnn_weights.pth'!")
        return

    model.eval() # Freeze training features (turns off dropout/batchnorm updates)

    correct_predictions = 0
    total_images = 0

    # 3. Validation Evaluation Loop
    print("Evaluating model performance against 10,000 unseen testing images...")
    with torch.no_grad(): # Disable gradient calculation registers to save memory and CPU cycles
        for images, labels in test_loader:
            outputs = model(images) # Shape: [100, 10]

            # Find the index of the highest logit value (this is the network's final guess)
            _, predicted_digits = torch.max(outputs.data, 1)

            # Track metrics
            total_images += labels.size(0)
            correct_predictions += (predicted_digits == labels).sum().item()

    # 4. Print Out Performance Metrics
    final_accuracy = (correct_predictions / total_images) * 100
    print("\n" + "="*40)
    print(f"📊 FINAL VALIDATION ACCURACY: {final_accuracy:.2f}%")
    print(f"✅ Correctly Classified: {correct_predictions} / {total_images} images")
    print("="*40)

if __name__ == "__main__":
    evaluate_accuracy()