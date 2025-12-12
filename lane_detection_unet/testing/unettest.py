import cv2
import torch
import numpy as np
from torchvision import transforms
from unet import UNet  


model_path = r"c:\Users\kinim\Desktop\autnomous\lane_detection_unet\testing\unet_lane_epoch_6.pth"  # Your trained model
video_source =0  # Set to 0 for webcam
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_size = (256, 256)  # Must match training size


# Load model
model = UNet(in_channels=3, out_channels=1).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.ToTensor()
])


cap = cv2.VideoCapture(video_source)
if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()

print("Running lane detection... Press 'q' to quit.")


cv2.namedWindow("Lane Detection (UNet)", cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        print(" End of stream or cannot fetch frame.")
        break

    
    resized = cv2.resize(frame, input_size)
    input_tensor = transform(resized).unsqueeze(0).to(device)

    
    with torch.no_grad():
        output = model(input_tensor)  # [1,1,H,W]
        mask = torch.sigmoid(output).squeeze().cpu().numpy()  # 0..1

    
    nonzero = np.count_nonzero(mask > 0.1)
    print(f"Output stats -> min: {mask.min():.4f}, max: {mask.max():.4f}, mean: {mask.mean():.4f}, non-zero pixels: {nonzero}")

    
    mask_img = (mask * 255).astype(np.uint8)
    mask_colored = cv2.applyColorMap(mask_img, cv2.COLORMAP_JET)

    
    blended = cv2.addWeighted(cv2.resize(frame, input_size), 0.7, mask_colored, 0.3, 0)


    cv2.imshow("Lane Detection (UNet)", blended)

    if cv2.waitKey(27) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()