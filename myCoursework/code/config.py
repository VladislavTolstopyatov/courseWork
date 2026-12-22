"""Конфигурация проекта: пути, классы, гиперпараметры, устройство."""
from pathlib import Path

# --- Пути ---
ROOT = Path(__file__).resolve().parent          # каталог code/
PROJECT = ROOT.parent                            # myCoursework/
DATA_DIR = PROJECT / "archive"                   # archive/H1..H6
SPLITS_CSV = ROOT / "data" / "splits.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

for d in (MODELS_DIR, REPORTS_DIR, SPLITS_CSV.parent):
    d.mkdir(parents=True, exist_ok=True)

# --- Классы DeFungi ---
# H1 — извитые септированные гиалиновые гифы (TSH)
# H2 — чётковидные септированные гифы с артроконидиями (BASH)
# H3 — группы/мозаики артроконидий (GMA)
# H5 — септированные гифы с хламидоконидиями (SHC)
# H6 — широкие коричневые (дематиевые) гифы (BBH)
CLASSES = ["H1", "H2", "H3", "H5", "H6"]
CLASS_RUS = {
    "H1": "извитые септированные гиалиновые гифы (TSH)",
    "H2": "чётковидные гифы с артроконидиями (BASH)",
    "H3": "группы артроконидий (GMA)",
    "H5": "гифы с хламидоконидиями (SHC)",
    "H6": "широкие коричневые гифы (BBH)",
}
NUM_CLASSES = len(CLASSES)

# --- Общие гиперпараметры ---
SEED = 42
IMG_SIZE = 224
VAL_FRACTION = 0.15   # доля валидации от полного набора
TEST_FRACTION = 0.15  # доля теста от полного набора
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# --- Обучение (CPU) ---
BATCH_SIZE_BASE = 32
BATCH_SIZE_TL = 16
EPOCHS_BASE = 12        # максимум эпох для baseline CNN
EPOCHS_TL_FROZEN = 5    # замороженный backbone (feature extraction)
EPOCHS_TL_FT = 4        # дообучение всей сети
EPOCHS_DINO_HEAD = 40   # только attention-голова на предвычисленных признаках
PATIENCE = 6            # ранняя остановка по val macro-F1
LR_BASE = 1e-3
LR_TL_FROZEN = 1e-3
LR_TL_FT = 1e-4
LR_DINO_HEAD = 5e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 2         # DataLoader на Windows

# --- DINOv2 (timm) ---
DINO_TIMM_NAME = "vit_small_patch14_dinov2.lvd142m"
DINO_PATCH = 14         # размер патча ViT-S/14
FEATURES_PATH = ROOT / "data" / "dinov2_features.npz"


def get_device():
    """Выбор устройства: CUDA/ROCm, DirectML недоступен -> CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
