
import torch
from torchvision import transforms
from PIL import Image
from model import TrafficSignCNN
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = TrafficSignCNN(num_classes=43).to(device)
model.load_state_dict(
    torch.load("models/best_model.pth", map_location=device)
)
model.eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

image_path = "stop.jpg"

if not os.path.exists(image_path):
    print("stop.jpg not found!")
    exit()

image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(image)
    probabilities = torch.softmax(output, dim=1)
    confidence, predicted_class = torch.max(probabilities, 1)

predicted = predicted_class.item()

# GTSRB class ID for a STOP sign
actual = 14

print("\nTRAFFIC SIGN CLASSIFIER")
print("-----------------------")
print("Predicted class:", predicted)
print("Confidence:", round(confidence.item() * 100, 2), "%")
print("Actual class:", actual)

if predicted == actual:
    print("Prediction: CORRECT")
    print("Accuracy: 100%")
else:
    print("Prediction: INCORRECT")
    print("Accuracy: 0%")


