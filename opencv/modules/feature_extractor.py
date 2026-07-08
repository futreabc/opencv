import numpy as np
from config import FACE_FEATURE_DIM


class FeatureExtractor:
    """特征提取模块：从InsightFace检测结果的Face对象中提取512维特征向量
    InsightFace内部使用ArcFace模型(ONNX Runtime推理)完成特征提取，
    无需TensorFlow/Keras，无需手动加载模型文件，检测时已自动完成特征提取
    """

    def __init__(self):
        """初始化特征提取器
        InsightFace的FaceAnalysis在检测人脸时已同时完成特征提取，
        embedding存储在Face对象的embedding属性中
        因此本模块无需额外加载模型，只需从检测结果中读取即可
        """
        self.model = None
        print("[初始化] 特征提取模块已就绪 (使用InsightFace内置ArcFace，无需额外模型)")

    def _load_model(self):
        """无需额外加载模型（InsightFace检测时已一并完成特征提取）"""
        pass

    def is_ready(self):
        """检查模块是否就绪（始终返回True，因为无需额外模型）"""
        return True

    def extract(self, face_obj):
        """从InsightFace Face对象中提取512维特征向量
        参数:
            face_obj: InsightFace检测返回的Face对象，
                      或对齐后的人脸图像(BGR numpy数组)
        返回:
            embedding: 归一化后的512维特征向量 (numpy数组)
        """
        if face_obj is None:
            return np.zeros(FACE_FEATURE_DIM)

        if hasattr(face_obj, 'embedding'):
            embedding = face_obj.embedding
            embedding = self._l2_normalize(embedding)
            return embedding

        return np.zeros(FACE_FEATURE_DIM)

    def extract_from_aligned(self, aligned_face, face_app):
        """从对齐后的人脸图像中提取特征向量（需要重新通过InsightFace推理）
        参数:
            aligned_face: 对齐后的人脸图像 (BGR格式)
            face_app: InsightFace FaceAnalysis实例
        返回:
            embedding: 归一化后的512维特征向量
        """
        if aligned_face is None or aligned_face.size == 0:
            return np.zeros(FACE_FEATURE_DIM)

        faces = face_app.get(aligned_face)
        if faces and len(faces) > 0:
            embedding = faces[0].embedding
            embedding = self._l2_normalize(embedding)
            return embedding

        return np.zeros(FACE_FEATURE_DIM)

    def extract_batch(self, face_objs):
        """批量提取多张人脸的特征向量
        参数:
            face_objs: Face对象列表
        返回:
            embeddings: 特征向量列表
        """
        embeddings = []
        for face_obj in face_objs:
            emb = self.extract(face_obj)
            embeddings.append(emb)
        return embeddings

    @staticmethod
    def _l2_normalize(embedding):
        """L2归一化：将特征向量归一化到单位球面上
        归一化后欧式距离等价于余弦距离，更适合人脸比对
        参数:
            embedding: 原始特征向量
        返回:
            归一化后的特征向量
        """
        norm = np.linalg.norm(embedding)
        if norm > 0:
            return embedding / norm
        return embedding

    @staticmethod
    def _l2_normalize_batch(embeddings):
        """批量L2归一化
        参数:
            embeddings: 特征向量矩阵，形状(N, dim)
        返回:
            归一化后的特征向量矩阵
        """
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        return embeddings / norms