from pathlib import Path

from pair_contrast.pair_contrast_model import (
    BartForContrastive as PairBart,
    T5ForContrastive as PairT5
)

from margin_contrast.margin_contrast_models import (
    BartForContrastive as MarginBart,
    T5ForContrastive as MarginT5
)


STUDENTS = {
    "t5-small": "google/flan-t5-small",
    "t5-base": "google/flan-t5-base",
    "bart-base": "facebook/bart-base",
    "distilbart": "sshleifer/distilbart-cnn-6-6"
}

TEACHERS = {
    "1-5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "3B": "Qwen/Qwen2.5-3B-Instruct",
    "7B": "Qwen/Qwen2.5-7B-Instruct"
}

MODELS = {
    "pair": {
        "t5": PairT5,
        "bart": PairBart
    },
    "margin": {
        "t5": MarginT5,
        "bart": MarginBart
    }
}


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data" / "samsum"

TRAIN_FILES = {
    teacher: DATA_DIR / teacher / "contrastive_train.jsonl"
    for teacher in TEACHERS
}

VALIDATION_FILE = DATA_DIR / "validation.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"

RESULTS_DIR = ROOT / "results" / "samsum"

ALIGNSCORE_PYTHON = (
    ROOT.parent
    / ".env-alignscore"
    / "Scripts"
    / "python.exe"
)


STUDENT = "t5-small"
TEACHER = "7B"
METHOD = "pair"



MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128

K = 3
USE_ORIGINAL_REF = True
CONTRAST_POLICY = "setwise"


MAX_STEPS = 15000
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 32
LEARNING_RATE = 3e-5

EVAL_BATCH_SIZE = 1
EVAL_STEPS = 500
SAVE_STEPS = 500
LOGGING_STEPS = 10

PREDICT_WITH_GENERATE = True
NUM_BEAMS = 5
EARLY_STOPPING = False


PAIR_THETA = 0.5
MARGIN_ALPHA = 0.5
MARGIN_THETA = 15


SEED = 1612
GRADIENT_CHECKPOINTING = True