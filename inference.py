import os
import cv2
import json
import torch
import argparse 
import numpy as np
from tqdm import tqdm
import torchvision.transforms as transforms

from models.DLinkNet.TopoKD_inference import TopoKD_Inference

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument('--config', type=str, required=True, 
                        help='Path to the training config json file')
    parser.add_argument('--checkpoint', type=str, required=True, 
                        help='Path to the pre-trained .pth weight file')
    parser.add_argument('--input_dir', type=str, required=True, 
                        help='Directory containing the test images')
    parser.add_argument('--output_dir', type=str, required=True, 
                        help='Directory to save the prediction masks')
    return parser.parse_args()

def main():
    args = parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    with open(args.config, 'r') as f:
        config = json.load(open(args.config))

    model = TopoKD_Inference(num_classes=2, config=config['model'])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)

    checkpoint = torch.load(args.checkpoint)
    
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    
    model.eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


    image_names = [f for f in os.listdir(args.input_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]

    with torch.no_grad():
        for img_name in tqdm(image_names, desc="Predicting"):
            img_path = os.path.join(args.input_dir, img_name)
            
            image = cv2.imread(img_path)
            if image is None:
                continue
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            input_tensor = transform(image_rgb).unsqueeze(0).to(device)

            pred_logits = model(input_tensor)

            pred_mask = torch.argmax(pred_logits, dim=1).squeeze(0).cpu().numpy()
            
            output_mask = (pred_mask * 255).astype(np.uint8)

            output_path = os.path.join(args.output_dir, img_name)
            cv2.imwrite(output_path, output_mask)

    print("Predictions are saved at:", args.output_dir)

if __name__ == '__main__':
    main()