import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
import config

class VanGoghDataset(Dataset):
    def __init__(self, root_vangogh, root_photo, transform=None):
        self.root_vangogh = root_vangogh
        self.root_photo = root_photo
        self.transform = transform

        self.vangogh_images = os.listdir(root_vangogh)
        self.photo_images = os.listdir(root_photo)
        self.length_dataset = max(len(self.vangogh_images), len(self.photo_images))
        self.vangogh_len = len(self.vangogh_images)
        self.photo_len = len(self.photo_images)

    def __len__(self):
        return self.length_dataset

    def __getitem__(self, index):
        vangogh_img_name = self.vangogh_images[index % self.vangogh_len]
        photo_img_name = self.photo_images[index % self.photo_len]

        vangogh_path = os.path.join(self.root_vangogh, vangogh_img_name)
        photo_path = os.path.join(self.root_photo, photo_img_name)

        vangogh_img = np.array(Image.open(vangogh_path).convert("RGB"))
        photo_img = np.array(Image.open(photo_path).convert("RGB"))

        if self.transform:
            augmentations = self.transform(image=vangogh_img, image0=photo_img)
            vangogh_img = augmentations["image"]
            photo_img = augmentations["image0"]

        return vangogh_img, photo_img

