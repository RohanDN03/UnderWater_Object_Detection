import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from pycocotools.coco import COCO
from PIL import Image
import os

from fbdpn import FBDPN  # your detection model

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

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        boxes, labels = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor([img_id])}

        if self.transform:
            image = self.transform(image)

        return image, target

# ========================== Collate Function ==========================
def collate_fn(batch):
    return tuple(zip(*batch))

# ========================== Main ==========================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset & Loader
    transform = transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor(),
    ])

    train_dataset = COCODataset(
        img_dir="DUO/train",  # ensure images are here
        ann_file="DUO/annotations/instances_train.json",
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2
    )

    # Number of classes (species + background)
    num_classes = len(train_dataset.coco.cats) + 1

    # Anchors mask for FBDPN (example, adjust based on your dataset)
    anchors_mask = [[3, 4, 5], [0, 1, 2], [6, 7, 8]]

    # Model
    model = FBDPN(anchors_mask=anchors_mask, num_classes=num_classes)
    model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    # Training loop
    num_epochs = 10
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            # FBDPN should return a dict of loss values
            losses = model(images, targets)  # make sure your model forward handles this
            loss = sum(loss for loss in losses.values())

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Avg Loss: {avg_loss:.4f}")

        # Save checkpoint
        torch.save(model.state_dict(), f"fbdpn_epoch{epoch+1}.pth")

    print(" Training completed successfully.")

if __name__ == "__main__":
    main()
