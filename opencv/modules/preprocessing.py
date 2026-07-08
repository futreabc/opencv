import cv2
import numpy as np
from config import GAUSSIAN_KERNEL, FRAME_WIDTH, FRAME_HEIGHT


def imread_chinese(path):
    """读取图片（支持中文路径）
    OpenCV的cv2.imread()不支持中文路径，会返回None
    解决方案：先用numpy读取文件字节流，再用cv2.imdecode解码
    参数:
        path: 图片文件路径（可包含中文）
    返回:
        BGR格式的图像 (numpy数组)，读取失败返回None
    """
    try:
        stream = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(stream, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None


class ImagePreprocessor:
    """图像预处理模块：对摄像头采集的原始图像进行标准化预处理"""

    def __init__(self, target_width=FRAME_WIDTH, target_height=FRAME_HEIGHT,
                 gaussian_kernel=GAUSSIAN_KERNEL):
        self.target_width = target_width
        self.target_height = target_height
        self.gaussian_kernel = gaussian_kernel

    def to_gray(self, image):
        """灰度转换：将BGR彩色图像转换为单通道灰度图
        参数:
            image: BGR格式的彩色图像 (numpy数组)
        返回:
            灰度图像 (单通道numpy数组)
        """
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def gaussian_denoise(self, image):
        """高斯降噪：使用高斯滤波器平滑图像，减少噪声干扰
        参数:
            image: 输入图像 (BGR或灰度均可)
        返回:
            降噪后的图像
        """
        return cv2.GaussianBlur(image, self.gaussian_kernel, 0)

    def resize(self, image, width=None, height=None):
        """尺寸缩放：将图像缩放到指定大小，保持宽高比
        参数:
            image: 输入图像
            width: 目标宽度 (None则按高度等比缩放)
            height: 目标高度 (None则按宽度等比缩放)
        返回:
            缩放后的图像
        """
        h, w = image.shape[:2]
        if width is None and height is None:
            return image
        if width is None:
            ratio = height / float(h)
            width = int(w * ratio)
        elif height is None:
            ratio = width / float(w)
            height = int(h * ratio)
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    def normalize_histogram(self, image):
        """直方图均衡化：增强图像对比度，改善光照不均的情况
        参数:
            image: 输入图像
        返回:
            对比度增强后的图像
        """
        if len(image.shape) == 2:
            return cv2.equalizeHist(image)
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def process(self, image):
        """完整预处理流水线：缩放 → 高斯降噪
        注意：MTCNN需要彩色图像输入，因此这里不做灰度转换
        灰度转换仅用于活体检测等辅助场景
        参数:
            image: 摄像头采集的原始BGR图像
        返回:
            预处理后的图像
        """
        result = self.resize(image, width=self.target_width, height=self.target_height)
        result = self.gaussian_denoise(result)
        return result