from pathlib import Path

ROOT = Path(__file__).parent
DATA_ROOT = ROOT / "assignment-dataset"

SEG_DIR = DATA_ROOT / "segmentation"
DET_DIR = DATA_ROOT / "detection"
CLS_DIR = DATA_ROOT / "classification"

OUT_DIR = ROOT / "outputs"
CKPT = OUT_DIR / "model.pt"


IMG_SIZE = 384


SEG_NUM_CLASSES = 2
SEG_CLASSES = ["background", "food"]


DET_CATID_TO_IDX = {1: 0, 2: 1, 3: 2}
DET_CLASSES = ["pan", "stirrer", "tap"]
DET_NUM_CLASSES = len(DET_CLASSES)

CLS_CLASSES = ["0", "0.25", "0.50", "0.75", "1.0"]
CLS_NUM_CLASSES = len(CLS_CLASSES)


FPN_OUT_CHANNELS = 256


SEED = 42
VAL_FRACTION = 0.2


EPOCHS_FROZEN = 4
EPOCHS_FINETUNE = 9
BATCH_SIZE = 6
LR_HEADS = 3e-3
LR_CLS_HEAD = 8e-4
LR_BACKBONE = 1e-4


WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.1
TARGET = 0.90


DET_SCORE_THRESH = 0.3
DET_NMS_THRESH = 0.5
DET_MAX_DET = 50
