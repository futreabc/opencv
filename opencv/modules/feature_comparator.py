import numpy as np
from config import MATCH_THRESHOLD


class FeatureComparator:
    """特征比对模块：通过计算欧式距离完成人脸匹配识别"""

    def __init__(self, threshold=MATCH_THRESHOLD):
        """初始化比对器
        参数:
            threshold: 匹配阈值，欧式距离小于此值则认为是同一人
                       典型值：0.8~1.0，值越小要求越严格
        """
        self.threshold = threshold

    def euclidean_distance(self, embedding1, embedding2):
        """计算两个特征向量之间的欧式距离
        公式: d = sqrt(sum((a_i - b_i)^2))
        参数:
            embedding1: 第一个人的128维特征向量
            embedding2: 第二个人的128维特征向量
        返回:
            distance: 欧式距离 (越小越相似)
        """
        diff = embedding1 - embedding2
        distance = np.sqrt(np.sum(np.square(diff)))
        return float(distance)

    def cosine_similarity(self, embedding1, embedding2):
        """计算两个特征向量之间的余弦相似度
        公式: cos(θ) = (A·B) / (||A|| × ||B||)
        参数:
            embedding1: 第一个人的128维特征向量
            embedding2: 第二个人的128维特征向量
        返回:
            similarity: 余弦相似度 (-1~1，越大越相似)
        """
        dot = np.sum(embedding1 * embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        similarity = dot / (norm1 * norm2)
        return float(similarity)

    def compare(self, embedding, database):
        """将一个特征向量与特征库中所有人进行比对
        参数:
            embedding: 待识别的人脸特征向量 (128维)
            database: 特征库字典，格式: {姓名: 特征向量}
        返回:
            result: 字典，包含:
                - 'name': 最匹配的姓名 (未匹配则为'Unknown')
                - 'distance': 最小欧式距离
                - 'confidence': 匹配置信度 (0~100%)
                - 'similarity': 余弦相似度
        """
        if not database:
            return {
                'name': 'Unknown',
                'distance': float('inf'),
                'confidence': 0.0,
                'similarity': 0.0
            }

        min_distance = float('inf')
        best_name = 'Unknown'
        best_similarity = 0.0

        for name, stored_embedding in database.items():
            distance = self.euclidean_distance(embedding, stored_embedding)
            if distance < min_distance:
                min_distance = distance
                best_name = name
                best_similarity = self.cosine_similarity(embedding, stored_embedding)

        if min_distance < self.threshold:
            confidence = max(0, (1.0 - min_distance / self.threshold)) * 100
        else:
            best_name = 'Unknown'
            confidence = 0.0

        return {
            'name': best_name,
            'distance': round(min_distance, 4),
            'confidence': round(confidence, 2),
            'similarity': round(best_similarity, 4)
        }

    def is_same_person(self, embedding1, embedding2):
        """判断两个特征向量是否属于同一个人
        参数:
            embedding1: 第一个人的特征向量
            embedding2: 第二个人的特征向量
        返回:
            is_same: True表示同一人，False表示不同人
            distance: 欧式距离
        """
        distance = self.euclidean_distance(embedding1, embedding2)
        return distance < self.threshold, distance