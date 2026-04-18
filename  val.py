import torch
from torchvision import transforms
from pycocotools.coco import COCO
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

from fbdpn import FBDPN  # detection model

# ========================== Dataset ==========================
class COCODataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, ann_file, transform=None):
        self.coco = COCO(ann_file)
        self.img_dir = img_dir
        self.transform = transform
        self.image_ids = list(self.coco.imgs.keys())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        path = os.path.join(self.img_dir, img_info["file_name"])
        image = Image.open(path).convert("RGB")

        if self.transform:
            image_tensor = self.transform(image)
        else:
            image_tensor = transforms.ToTensor()(image)

        return image, image_tensor, img_info["file_name"]

# ========================== Visualization ==========================
def visualize(image, boxes, labels, scores, score_thresh=0.3):
    fig, ax = plt.subplots(1, figsize=(10, 10))
    ax.imshow(image)
    for box, label, score in zip(boxes, labels, scores):
        if score < score_thresh:
            continue
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor='lime', facecolor='none')
        ax.add_patch(rect)
        ax.text(x1, y1 - 5, f"{label}:{score:.2f}", color='yellow', fontsize=8, weight='bold')
    plt.show()

# ========================== Main ==========================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset
    transform = transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor(),
    ])

    test_dataset = COCODataset(
        img_dir="DUO/test",
        ann_file="DUO/annotations/instances_test.json",
        transform=transform
    )

    # Model
    num_classes = len(test_dataset.coco.cats) + 1
    model = FBDPN(num_classes=num_classes)
    model.load_state_dict(torch.load("fbdpn_epoch10.pth", map_location=device))
    model.to(device)
    model.eval()

    # Inference loop
    for i in range(5):  # visualize 5 random test images
        image, image_tensor, file_name = test_dataset[i]
        image_tensor = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            preds = model(image_tensor)

        preds = preds[0]  # first image
        boxes = preds["boxes"].cpu().numpy()
        labels = preds["labels"].cpu().numpy()
        scores = preds["scores"].cpu().numpy()

        print(f"Results for {file_name}:")
        print("Detected boxes:", boxes.shape[0])

        visualize(image, boxes, labels, scores)

if __name__ == "__main__":
    main()