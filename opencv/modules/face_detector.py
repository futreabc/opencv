import numpy as np
import insightface
from insightface.app import FaceAnalysis
from config import INSIGHTFACE_MODEL_NAME


class FaceDetector:
    """人脸检测模块：使用InsightFace内置的RetinaFace/SCRFD检测器定位人脸和五点关键点
    InsightFace基于ONNX Runtime推理，无需TensorFlow，体积小、速度快
    内置检测模型为SCRFD（与RetinaFace同系列，精度更高）
    """

    def __init__(self):
        """初始化InsightFace人脸分析器
        使用buffalo_sc模型包（超轻量，约30MB），首次运行自动下载
        ctx_id=-1 表示使用CPU推理，det_size为检测输入尺寸
        """
        self.app = FaceAnalysis(name=INSIGHTFACE_MODEL_NAME, providers=['CPUExecutionProvider'])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        print(f"[初始化] InsightFace人脸检测器已就绪 (模型={INSIGHTFACE_MODEL_NAME}, ONNX Runtime后端)")

    def detect(self, image):
        """检测图像中的所有人脸
        参数:
            image: BGR格式的图像 (numpy数组，OpenCV默认格式)
        返回:
            faces: 人脸信息列表，每个人脸包含:
                - 'box': [x, y, width, height] 人脸边界框
                - 'confidence': 检测置信度
                - 'keypoints': 五个关键点字典
                    {'left_eye': (x,y), 'right_eye': (x,y),
                     'nose': (x,y), 'mouth_left': (x,y), 'mouth_right': (x,y)}
                - '_face_obj': InsightFace原始Face对象(供特征提取模块使用)
        """
        raw_faces = self.app.get(image)

        if not raw_faces:
            return []

        faces = []
        for face_obj in raw_faces:
            bbox = face_obj.bbox
            x1, y1, x2, y2 = bbox
            w = x2 - x1
            h = y2 - y1

            kps = face_obj.kps
            face_dict = {
                'box': [int(x1), int(y1), int(w), int(h)],
                'confidence': float(face_obj.det_score),
                'keypoints': {
                    'left_eye': (float(kps[0][0]), float(kps[0][1])),
                    'right_eye': (float(kps[1][0]), float(kps[1][1])),
                    'nose': (float(kps[2][0]), float(kps[2][1])),
                    'mouth_left': (float(kps[3][0]), float(kps[3][1])),
                    'mouth_right': (float(kps[4][0]), float(kps[4][1])),
                },
                '_face_obj': face_obj,
            }
            faces.append(face_dict)

        return faces

    def get_face_box(self, face_info):
        """从检测结果中提取人脸边界框坐标
        参数:
            face_info: 单个人脸的检测结果字典
        返回:
            (x, y, w, h): 人脸边界框的左上角坐标和宽高
        """
        box = face_info['box']
        x, y, w, h = box[0], box[1], box[2], box[3]
        return x, y, w, h

    def get_landmarks(self, face_info):
        """从检测结果中提取五点关键点坐标
        参数:
            face_info: 单个人脸的检测结果字典
        返回:
            landmarks: 形状为(5,2)的numpy数组，每行是一个关键点的(x,y)坐标
            顺序为：左眼、右眼、鼻尖、左嘴角、右嘴角
        """
        keypoints = face_info['keypoints']
        left_eye = keypoints['left_eye']
        right_eye = keypoints['right_eye']
        nose = keypoints['nose']
        mouth_left = keypoints['mouth_left']
        mouth_right = keypoints['mouth_right']
        landmarks = np.array([
            left_eye, right_eye, nose, mouth_left, mouth_right
        ], dtype=np.float32)
        return landmarks

    def get_confidence(self, face_info):
        """获取人脸检测的置信度
        参数:
            face_info: 单个人脸的检测结果字典
        返回:
            confidence: 检测置信度 (0~1之间)
        """
        return face_info['confidence']

    def get_face_obj(self, face_info):
        """获取InsightFace原始Face对象(供特征提取模块直接使用)
        参数:
            face_info: 单个人脸的检测结果字典
        返回:
            face_obj: InsightFace Face对象，包含embedding等属性
        """
        return face_info.get('_face_obj', None)

    def crop_face(self, image, face_info, margin=20):
        """从原图中裁剪出人脸区域
        参数:
            image: 原始图像
            face_info: 人脸检测结果
            margin: 裁剪时向外扩展的边距(像素)，防止裁剪过紧
        返回:
            face_crop: 裁剪出的人脸图像区域
        """
        x, y, w, h = self.get_face_box(face_info)
        h_img, w_img = image.shape[:2]
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(w_img, x + w + margin)
        y2 = min(h_img, y + h + margin)
        face_crop = image[y1:y2, x1:x2]
        return face_crop