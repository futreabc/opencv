"""
=============================================================
  人脸识别系统 - Web前端服务
  技术栈: Flask + HTML5 + JavaScript + Bootstrap
  功能: 提供可视化Web界面，支持人脸录入、实时识别、
        人员管理、日志查看等操作
=============================================================
"""

import os
import sys
import json
import base64
import io
from datetime import datetime

# 修复Windows终端中文乱码
if sys.platform == 'win32':
    os.system('chcp 65001 >nul 2>&1')
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS

from config import CAMERA_INDEX, MATCH_THRESHOLD, FACE_FEATURE_DIM
from modules.preprocessing import ImagePreprocessor, imread_chinese
from modules.face_detector import FaceDetector
from modules.feature_extractor import FeatureExtractor
from modules.feature_comparator import FeatureComparator
from modules.liveness import LivenessDetector
from modules.database import Database
from utils.logger import Logger

logger = Logger(name="WebServer")

# 初始化Flask应用
app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)
app.config['SECRET_KEY'] = 'face-recognition-secret-key'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 最大16MB上传

# 全局系统组件
class FaceRecognitionSystem:
    """人脸识别系统核心类"""

    def __init__(self):
        print("\n" + "="*55)
        print("    Web服务器初始化中...")
        print("="*55)

        self.preprocessor = ImagePreprocessor()
        self.detector = FaceDetector()
        self.extractor = FeatureExtractor()
        self.comparator = FeatureComparator(threshold=MATCH_THRESHOLD)
        self.liveness_detector = LivenessDetector()
        self.database = Database()

        print("="*55)
        print("    Web服务器初始化完成")
        print("="*55)

    def process_image(self, image_data):
        """处理上传的图片数据
        参数:
            image_data: base64编码的图片字符串或numpy数组
        返回:
            image: BGR格式的OpenCV图像
        """
        if isinstance(image_data, str) and image_data.startswith('data:image'):
            # 从base64数据URI解码
            base64_str = image_data.split(',')[1]
            img_bytes = base64.b64decode(base64_str)
            nparr = np.frombuffer(img_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif isinstance(image_data, str):
            # 从文件路径读取
            image = imread_chinese(image_data)
        else:
            image = image_data
        return image

    def detect_and_recognize(self, image):
        """检测并识别人脸
        参数:
            image: BGR格式图像
        返回:
            results: 识别结果列表
            annotated_image: 标注后的图像(base64)
        """
        if image is None:
            return [], None

        # 预处理
        processed = self.preprocessor.process(image)

        # 人脸检测
        faces = self.detector.detect(processed)

        # 加载特征库
        db = self.database.load_all_features()

        results = []
        for face_info in faces:
            face_obj = self.detector.get_face_obj(face_info)
            embedding = self.extractor.extract(face_obj)

            # 特征比对
            match_result = self.comparator.compare(embedding, db)

            # 活体检测
            face_crop = self.detector.crop_face(processed, face_info)
            landmarks = self.detector.get_landmarks(face_info)
            liveness = self.liveness_detector.detect(face_crop, landmarks)

            # 保存日志
            self.database.save_log(
                match_result['name'],
                match_result['confidence'],
                match_result['distance']
            )

            box = face_info['box']
            results.append({
                'box': box,
                'name': match_result['name'],
                'confidence': match_result['confidence'],
                'distance': match_result['distance'],
                'similarity': match_result['similarity'],
                'liveness': liveness,
                'detection_confidence': face_info['confidence']
            })

        # 绘制标注
        annotated = self._draw_results(processed.copy(), results)

        # 转换为base64
        _, buffer = cv2.imencode('.jpg', annotated)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return results, img_base64

    def register_face(self, image, name):
        """注册人脸
        参数:
            image: BGR格式图像
            name: 姓名
        返回:
            success: 是否成功
            message: 提示信息
        """
        if image is None:
            return False, "无法读取图片"

        processed = self.preprocessor.process(image)
        faces = self.detector.detect(processed)

        if not faces:
            return False, "未检测到人脸，请调整角度或光线"

        if len(faces) > 1:
            return False, "检测到多张人脸，请确保只有一人"

        face_obj = self.detector.get_face_obj(faces[0])
        embedding = self.extractor.extract(face_obj)

        # 检查是否已存在
        existing = self.database.load_all_features()
        if name in existing:
            # 更新已有特征
            self.database.save_feature(name, embedding)
            return True, f"已更新 {name} 的人脸特征"

        self.database.save_feature(name, embedding)
        return True, f"成功录入 {name} 的人脸特征"

    def _draw_results(self, image, results):
        """在图像上绘制识别结果"""
        for r in results:
            x, y, w, h = r['box']
            name = r['name']
            conf = r['confidence']
            liveness = r['liveness']

            # 根据识别结果选择颜色
            if name == 'Unknown':
                color = (0, 0, 255)  # 红色 - 未知
            elif not liveness['is_real']:
                color = (0, 255, 255)  # 黄色 - 活体检测失败
            else:
                color = (0, 255, 0)  # 绿色 - 识别成功

            # 绘制人脸框
            cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)

            # 绘制标签背景
            label = f"{name} {conf:.1f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(image, (x, y-th-10), (x+tw, y), color, -1)
            cv2.putText(image, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        return image


# 初始化系统
system = FaceRecognitionSystem()


# ==================== 路由定义 ====================

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/status')
def api_status():
    """获取系统状态"""
    try:
        names = system.database.list_all_names()
        return jsonify({
            'success': True,
            'registered_count': len(names),
            'registered_names': names,
            'threshold': MATCH_THRESHOLD,
            'feature_dim': FACE_FEATURE_DIM
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/api/recognize', methods=['POST'])
def api_recognize():
    """图片识别API"""
    try:
        data = request.get_json()
        image_data = data.get('image')

        if not image_data:
            return jsonify({'success': False, 'error': '未提供图片数据'})

        image = system.process_image(image_data)
        results, annotated_b64 = system.detect_and_recognize(image)

        return jsonify({
            'success': True,
            'results': results,
            'annotated_image': f'data:image/jpeg;base64,{annotated_b64}',
            'face_count': len(results)
        })
    except Exception as e:
        logger.error(f"识别错误: {e}")
        return jsonify({'success': False, 'error': str(e)})


@app.route('/api/register', methods=['POST'])
def api_register():
    """人脸录入API"""
    try:
        data = request.get_json()
        image_data = data.get('image')
        name = data.get('name', '').strip()

        if not image_data:
            return jsonify({'success': False, 'error': '未提供图片数据'})
        if not name:
            return jsonify({'success': False, 'error': '姓名不能为空'})

        image = system.process_image(image_data)
        success, message = system.register_face(image, name)

        return jsonify({
            'success': success,
            'message': message
        })
    except Exception as e:
        logger.error(f"录入错误: {e}")
        return jsonify({'success': False, 'error': str(e)})


@app.route('/api/people')
def api_people():
    """获取所有已注册人员"""
    try:
        names = system.database.list_all_names()
        return jsonify({
            'success': True,
            'people': names,
            'count': len(names)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/api/delete', methods=['POST'])
def api_delete():
    """删除人员"""
    try:
        data = request.get_json()
        name = data.get('name', '').strip()

        if not name:
            return jsonify({'success': False, 'error': '姓名不能为空'})

        success = system.database.delete_feature(name)
        return jsonify({
            'success': success,
            'message': f'已删除 {name}' if success else f'未找到 {name}'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/api/logs')
def api_logs():
    """获取识别日志"""
    try:
        limit = request.args.get('limit', 100, type=int)
        logs = system.database.load_logs(limit=limit)
        return jsonify({
            'success': True,
            'logs': logs,
            'count': len(logs)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


# 摄像头视频流生成器
def generate_camera_frames():
    """生成摄像头视频流帧"""
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 每隔几帧做一次识别（降低CPU负载）
        _, annotated_b64 = system.detect_and_recognize(frame)

        # 将base64转回图像用于流输出
        if annotated_b64:
            img_data = base64.b64decode(annotated_b64)
            nparr = np.frombuffer(img_data, np.uint8)
            annotated = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            annotated = frame

        # 编码为JPEG
        ret, buffer = cv2.imencode('.jpg', annotated)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()


@app.route('/api/camera_stream')
def api_camera_stream():
    """摄像头实时视频流"""
    return Response(
        generate_camera_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


if __name__ == '__main__':
    print("\n" + "="*55)
    print("    启动Web服务器...")
    print("    访问地址: http://127.0.0.1:5000")
    print("="*55)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)