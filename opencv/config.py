import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_DB_DIR = os.path.join(BASE_DIR, "face_db")
LOG_DIR = os.path.join(BASE_DIR, "logs")
MODEL_DIR = os.path.join(BASE_DIR, "model")

FACE_IMAGE_SIZE = 112

FACE_FEATURE_DIM = 512

MATCH_THRESHOLD = 0.5

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

GAUSSIAN_KERNEL = (3, 3)

LIVENESS_THRESHOLD = 0.3
LIVENESS_FRAMES = 3

INSIGHTFACE_MODEL_NAME = "buffalo_sc"

MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = "123456"
MYSQL_DATABASE = "face_recognition"
MYSQL_CHARSET = "utf8mb4"

for d in [FACE_DB_DIR, LOG_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)