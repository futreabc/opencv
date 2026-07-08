import cv2
import numpy as np


class Visualizer:
    """可视化模块：在OpenCV窗口中绘制人脸识别结果"""

    # 预定义颜色 (BGR格式)
    COLOR_GREEN = (0, 255, 0)
    COLOR_RED = (0, 0, 255)
    COLOR_YELLOW = (0, 255, 255)
    COLOR_WHITE = (255, 255, 255)
    COLOR_BLUE = (255, 100, 0)

    def __init__(self):
        """初始化可视化器"""
        pass

    def draw_face_box(self, image, x, y, w, h, color=None, thickness=2):
        """在图像上绘制人脸矩形框
        参数:
            image: 要绘制的图像 (会被直接修改)
            x, y, w, h: 矩形框的左上角坐标和宽高
            color: 框的颜色 (BGR格式)，默认绿色
            thickness: 线条粗细
        """
        if color is None:
            color = self.COLOR_GREEN
        cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)

    def draw_name_label(self, image, name, x, y, confidence=None,
                        is_real=True, color=None):
        """在人脸框上方标注识别姓名和匹配置信度
        参数:
            image: 要绘制的图像
            name: 识别出的姓名
            x, y: 人脸框左上角坐标
            confidence: 匹配置信度 (0~100)
            is_real: 是否通过活体检测
            color: 文字颜色，默认根据识别结果自动选择
        """
        if color is None:
            if name == 'Unknown':
                color = self.COLOR_RED
            elif not is_real:
                color = self.COLOR_YELLOW
            else:
                color = self.COLOR_GREEN

        label = name
        if confidence is not None:
            label += f" {confidence:.1f}%"
        if not is_real:
            label += " [照片?]"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        cv2.rectangle(image, (x, y - text_h - 10), (x + text_w, y), color, -1)
        cv2.putText(image, label, (x, y - 5), font, font_scale,
                    self.COLOR_WHITE, thickness, cv2.LINE_AA)

    def draw_landmarks(self, image, landmarks, color=None, radius=2):
        """在图像上绘制五点关键点
        参数:
            image: 要绘制的图像
            landmarks: 关键点坐标，形状(5,2)
            color: 点的颜色，默认黄色
            radius: 点的半径
        """
        if color is None:
            color = self.COLOR_YELLOW
        for point in landmarks:
            x, y = int(point[0]), int(point[1])
            cv2.circle(image, (x, y), radius, color, -1)

    def draw_liveness_info(self, image, liveness_result, x, y, w):
        """在人脸框下方绘制活体检测信息
        参数:
            image: 要绘制的图像
            liveness_result: 活体检测结果字典
            x, y, w: 人脸框的位置和宽度
        """
        if liveness_result is None:
            return
        is_real = liveness_result.get('is_real', True)
        score = liveness_result.get('liveness_score', 0)
        detail = liveness_result.get('detail', '')
        color = self.COLOR_GREEN if is_real else self.COLOR_YELLOW
        label = f"Liveness: {score:.2f} - {detail}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        cv2.putText(image, label, (x, y + w + 15), font, font_scale,
                    color, 1, cv2.LINE_AA)

    def draw_fps(self, image, fps):
        """在图像左上角绘制FPS信息
        参数:
            image: 要绘制的图像
            fps: 当前帧率
        """
        label = f"FPS: {fps:.1f}"
        cv2.putText(image, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, self.COLOR_BLUE, 2, cv2.LINE_AA)

    def draw_info_panel(self, image, registered_count, threshold):
        """在图像右上角绘制系统信息面板
        参数:
            image: 要绘制的图像
            registered_count: 已注册人数
            threshold: 匹配阈值
        """
        info_lines = [
            f"Registered: {registered_count}",
            f"Threshold: {threshold}",
        ]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        for i, line in enumerate(info_lines):
            cv2.putText(image, line, (image.shape[1] - 200, 25 + i * 22),
                        font, font_scale, self.COLOR_WHITE, 1, cv2.LINE_AA)

    def draw_face_result(self, image, face_info, result, liveness_result=None):
        """绘制单个人脸的完整识别结果（矩形框 + 姓名 + 置信度 + 活体信息）
        参数:
            image: 要绘制的图像
            face_info: MTCNN检测到的人脸信息
            result: 特征比对结果字典
            liveness_result: 活体检测结果 (可选)
        """
        box = face_info['box']
        x, y, w, h = box[0], box[1], box[2], box[3]
        is_real = True
        if liveness_result is not None:
            is_real = liveness_result.get('is_real', True)
        if result['name'] == 'Unknown':
            box_color = self.COLOR_RED
        elif not is_real:
            box_color = self.COLOR_YELLOW
        else:
            box_color = self.COLOR_GREEN
        self.draw_face_box(image, x, y, w, h, color=box_color)
        self.draw_name_label(image, result['name'], x, y,
                             result.get('confidence'), is_real, box_color)
        if liveness_result is not None:
            self.draw_liveness_info(image, liveness_result, x, y, h)