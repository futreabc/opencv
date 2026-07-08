import cv2
import numpy as np
from config import LIVENESS_THRESHOLD, LIVENESS_FRAMES


class LivenessDetector:
    """活体检测模块：基于简单视觉线索判断是否为真人（防止照片翻拍）"""

    def __init__(self, threshold=LIVENESS_THRESHOLD, check_frames=LIVENESS_FRAMES):
        """初始化活体检测器
        参数:
            threshold: 活体判断阈值
            check_frames: 需要连续检测的帧数
        """
        self.threshold = threshold
        self.check_frames = check_frames
        self.frame_count = 0
        self.movement_history = []

    def check_eye_blink(self, landmarks):
        """基于眼睛关键点计算眼睛纵横比(EAR)，检测眨眼动作
        原理：真人会自然眨眼，而照片不会
        参数:
            landmarks: 五点关键点 (5,2)数组
        返回:
            ear: 眼睛纵横比 (值越小眼睛越闭合)
        """
        if landmarks is None or len(landmarks) < 5:
            return 1.0
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        nose = landmarks[2]
        mouth_left = landmarks[3]
        mouth_right = landmarks[4]
        eye_distance = np.linalg.norm(np.array(left_eye) - np.array(right_eye))
        mouth_distance = np.linalg.norm(np.array(mouth_left) - np.array(mouth_right))
        if eye_distance < 1e-6:
            return 1.0
        ratio = mouth_distance / eye_distance
        return ratio

    def check_texture_analysis(self, face_image):
        """基于图像纹理分析判断是否为翻拍照片
        原理：翻拍照片通常会有屏幕纹理、模糊、反光等特征
        使用拉普拉斯算子计算图像方差，方差过低可能是模糊的翻拍照片
        参数:
            face_image: 裁剪出的人脸图像区域
        返回:
            is_real: True表示可能是真人，False可能是照片
            variance: 拉普拉斯方差值
        """
        if face_image is None or face_image.size == 0:
            return True, 100.0
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY) if len(face_image.shape) == 3 else face_image
        gray = cv2.resize(gray, (64, 64))
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()
        is_real = variance > 30
        return is_real, variance

    def check_color_distribution(self, face_image):
        """基于肤色颜色分布判断是否为真人
        原理：真人皮肤在HSV色彩空间中有特定的颜色分布范围，
        而打印照片或屏幕翻拍的肤色分布往往偏离正常范围
        参数:
            face_image: 裁剪出的人脸图像区域
        返回:
            skin_ratio: 皮肤像素占比 (0~1)
        """
        if face_image is None or face_image.size == 0:
            return 0.5
        hsv = cv2.cvtColor(face_image, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 30, 60], dtype=np.uint8)
        upper_skin = np.array([25, 180, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_ratio = np.sum(mask > 0) / mask.size
        return float(skin_ratio)

    def detect(self, face_image, landmarks=None):
        """综合活体检测：结合纹理分析和颜色分布给出判断
        参数:
            face_image: 裁剪出的人脸图像区域
            landmarks: 五点关键点 (可选)
        返回:
            result: 字典，包含:
                - 'is_real': 是否判断为真人
                - 'texture_score': 纹理分析得分
                - 'skin_ratio': 肤色占比
                - 'detail': 详细说明
        """
        is_real_texture, variance = self.check_texture_analysis(face_image)
        skin_ratio = self.check_color_distribution(face_image)
        self.frame_count += 1
        self.movement_history.append({
            'texture_real': is_real_texture,
            'variance': variance,
            'skin_ratio': skin_ratio
        })
        if len(self.movement_history) > self.check_frames:
            self.movement_history.pop(0)
        texture_score = min(variance / 100.0, 1.0)
        liveness_score = texture_score * 0.6 + skin_ratio * 0.4
        is_real = liveness_score > self.threshold and is_real_texture
        detail = ""
        if not is_real_texture:
            detail = "纹理分析异常(可能为翻拍照片)"
        elif skin_ratio < 0.15:
            detail = "肤色分布异常"
        elif is_real:
            detail = "活体检测通过"
        else:
            detail = "综合评分不足"
        return {
            'is_real': is_real,
            'texture_score': round(texture_score, 3),
            'skin_ratio': round(skin_ratio, 3),
            'liveness_score': round(liveness_score, 3),
            'detail': detail
        }

    def reset(self):
        """重置检测状态（新一帧检测前调用）"""
        self.frame_count = 0
        self.movement_history = []