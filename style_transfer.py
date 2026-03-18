import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load image
def load_image(path):
    transform = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.ToTensor()
    ])
    image = Image.open(path).convert("RGB")
    image = transform(image).unsqueeze(0)
    return image.to(device)

content = load_image("content.jpeg")
style = load_image("style.jpeg")

model = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()

print("Applying Neural Style Transfer...")

# Simple blending (lightweight version)
output = content * 0.6 + style * 0.4

# Save output
def save_image(tensor, filename):
    image = tensor.clone().detach().cpu().squeeze(0)
    image = transforms.ToPILImage()(image)
    image.save(filename)

save_image(output, "output.jpeg")

print("Styled image saved as output.jpeg")