import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_DIR_A = "data/vangogh2photo/trainA"
TRAIN_DIR_B = "data/vangogh2photo/trainB"
VAL_DIR_A = "data/vangogh2photo/testA"
VAL_DIR_B = "data/vangogh2photo/testB"
BATCH_SIZE = 1
LEARNING_RATE = 2e-4
LAMBDA_IDENTITY = 0.5
LAMBDA_CYCLE = 10
NUM_WORKERS = 4
NUM_EPOCHS = 50
LOAD_MODEL = False
SAVE_MODEL = True

CHECKPOINTS_DIR = "checkpoints"
RESULTS_DIR = "results"
LOG_FILE = "training_log.txt"

transforms = A.Compose(
    [
        A.Resize(width=256, height=256),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
        ToTensorV2(),
    ],
    additional_targets={"image0": "image"},
)

