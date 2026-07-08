"""
=============================================================
  纯人脸识别算法系统 - 本科计算机毕设
  技术栈：Python + OpenCV + InsightFace + ONNX Runtime
  核心流程：摄像头采集 → OpenCV图像预处理
           → InsightFace(SCRFD)人脸检测+五点定位
           → 仿射变换人脸对齐 → ArcFace提取512维特征向量
           → 欧式距离匹配识别
=============================================================

使用说明：
  1. 安装依赖：pip install -r requirements.txt
  2. 首次运行时InsightFace会自动下载模型(约30MB)，无需手动下载
  3. 运行本文件：python main.py
  4. 按照菜单提示操作：
     - 先选择"1"录入人脸（对着摄像头按空格拍照录入）
     - 再选择"2"开始实时识别
     - 选择"5"查看已注册人员
     - 选择"0"退出

快捷键说明（识别/录入模式下）：
  空格键 - 拍照录入（录入模式）/ 无操作（识别模式）
  Q键    - 退出当前模式
=============================================================
"""

import os
import sys
import time

# 修复Windows终端中文乱码：设置控制台代码页为UTF-8
if sys.platform == 'win32':
    os.system('chcp 65001 >nul 2>&1')
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import cv2
import numpy as np

from config import CAMERA_INDEX, MATCH_THRESHOLD
from modules.preprocessing import ImagePreprocessor, imread_chinese
from modules.face_detector import FaceDetector
from modules.feature_extractor import FeatureExtractor
from modules.feature_comparator import FeatureComparator
from modules.liveness import LivenessDetector
from modules.database import Database
from utils.visualization import Visualizer
from utils.logger import Logger

logger = Logger(name="FaceRecognition")


class FaceRecognitionSystem:
    """人脸识别算法系统主类：串联所有模块，完成完整的识别流程"""

    def __init__(self):
        """初始化系统的所有模块组件"""
        logger.info("========== 人脸识别系统初始化 ==========")

        # 1. 图像预处理模块
        self.preprocessor = ImagePreprocessor()
        logger.info("[1/6] 图像预处理模块 - 初始化完成")

        # 2. 人脸检测模块 (InsightFace SCRFD)
        self.detector = FaceDetector()
        logger.info("[2/6] InsightFace人脸检测模块 - 初始化完成")

        # 3. 特征提取模块 (ArcFace，检测时已一并完成)
        self.extractor = FeatureExtractor()
        logger.info("[3/6] ArcFace特征提取模块 - 初始化完成")

        # 4. 特征比对模块
        self.comparator = FeatureComparator(threshold=MATCH_THRESHOLD)
        logger.info(f"[4/6] 特征比对模块 - 初始化完成 (阈值={MATCH_THRESHOLD})")

        # 5. 活体检测模块
        self.liveness = LivenessDetector()
        logger.info("[5/6] 活体检测模块 - 初始化完成")

        # 6. 数据存储模块
        self.database = Database()
        logger.info("[6/6] 数据存储模块 - 初始化完成")

        # 可视化工具
        self.visualizer = Visualizer()

        # 摄像头
        self.cap = None

        logger.info("========== 系统初始化完成 ==========\n")

    def _open_camera(self):
        """打开摄像头
        返回:
            success: 是否成功打开
        """
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            logger.error("无法打开摄像头，请检查摄像头连接")
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        logger.info("摄像头已打开")
        return True

    def _close_camera(self):
        """关闭摄像头"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        cv2.destroyAllWindows()
        logger.info("摄像头已关闭")

    def _process_single_frame(self, frame):
        """对单帧图像执行完整的识别流水线
        流程：预处理 → 人脸检测(含特征提取) → 特征比对 → 活体检测 → 可视化
        InsightFace检测时已同时完成特征提取，无需额外步骤
        参数:
            frame: 摄像头采集的原始BGR图像
        返回:
            frame: 绘制了识别结果的图像
            results: 识别结果列表，每个元素是字典
        """
        # 步骤1：图像预处理（缩放 + 高斯降噪）
        processed = self.preprocessor.process(frame)

        # 步骤2：InsightFace人脸检测 + 五点关键点定位 + ArcFace特征提取
        # InsightFace在一次前向推理中同时完成：检测、关键点、特征向量
        faces_info = self.detector.detect(processed)

        results = []

        if len(faces_info) == 0:
            return processed, results

        # 加载特征库
        db_features = self.database.load_all_features()
        feature_db = {}
        for name, feat_list in db_features.items():
            feature_db[name] = np.array(feat_list)

        for face_info in faces_info:
            # 步骤3：从检测结果中直接获取512维特征向量
            # InsightFace检测时已通过ArcFace模型完成特征提取
            face_obj = self.detector.get_face_obj(face_info)
            embedding = self.extractor.extract(face_obj)

            # 步骤4：获取五点关键点（用于对齐可视化）
            landmarks = self.detector.get_landmarks(face_info)

            # 步骤5：欧式距离计算完成人脸匹配识别
            match_result = self.comparator.compare(embedding, feature_db)

            # 步骤6：活体检测
            x, y, w, h = self.detector.get_face_box(face_info)
            face_crop = processed[max(0, y):y + h, max(0, x):x + w]
            liveness_result = self.liveness.detect(face_crop, landmarks)

            # 步骤7：OpenCV窗口可视化
            self.visualizer.draw_face_result(
                processed, face_info, match_result, liveness_result
            )
            self.visualizer.draw_landmarks(processed, landmarks)

            # 记录识别日志
            if match_result['name'] != 'Unknown':
                self.database.save_log(
                    match_result['name'],
                    match_result['confidence'],
                    match_result['distance']
                )

            results.append({
                'match': match_result,
                'liveness': liveness_result
            })

        return processed, results

    def register_face(self, name):
        """人脸录入模式：从摄像头采集人脸并录入特征库
        参数:
            name: 要录入的人名
        """
        logger.info(f"开始录入人脸: {name}")
        print(f"\n{'='*40}")
        print(f"  人脸录入模式 - {name}")
        print(f"  请正对摄像头，按【空格键】拍照采集")
        print(f"  需采集3张，按【Q键】可提前退出")
        print(f"{'='*40}\n")

        if not self._open_camera():
            return

        captured_embeddings = []
        capture_count = 0
        target_captures = 3
        flash_frames = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                logger.error("摄像头读取失败")
                break

            processed = self.preprocessor.process(frame)
            faces_info = self.detector.detect(processed)

            # 在画面上显示检测到的人脸框和关键点
            for face_info in faces_info:
                x, y, w, h = self.detector.get_face_box(face_info)
                self.visualizer.draw_face_box(processed, x, y, w, h)
                landmarks = self.detector.get_landmarks(face_info)
                self.visualizer.draw_landmarks(processed, landmarks)

            # 拍照闪烁效果：画面短暂变白
            if flash_frames > 0:
                white_overlay = np.ones_like(processed) * 255
                processed = cv2.addWeighted(processed, 0.5, white_overlay, 0.5, 0)
                flash_frames -= 1

            # 顶部状态栏
            h_img, w_img = processed.shape[:2]
            cv2.rectangle(processed, (0, 0), (w_img, 90), (40, 40, 40), -1)

            # 录入姓名
            cv2.putText(processed, f"Register: {name}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # 采集进度条
            bar_x, bar_y, bar_w, bar_h = 10, 40, 200, 20
            cv2.rectangle(processed, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                          (100, 100, 100), -1)
            progress = int(bar_w * capture_count / target_captures)
            if progress > 0:
                cv2.rectangle(processed, (bar_x, bar_y), (bar_x + progress, bar_y + bar_h),
                              (0, 200, 0), -1)
            cv2.putText(processed, f"{capture_count}/{target_captures}",
                        (bar_x + bar_w + 10, bar_y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # 人脸状态提示
            if len(faces_info) == 0:
                cv2.putText(processed, "No face detected!", (10, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            elif len(faces_info) > 1:
                cv2.putText(processed, f"{len(faces_info)} faces! Keep 1 only", (10, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
            else:
                cv2.putText(processed, "Face OK! Press SPACE", (10, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # 底部操作提示
            cv2.rectangle(processed, (0, h_img - 40), (w_img, h_img), (40, 40, 40), -1)
            cv2.putText(processed, "SPACE=Capture   Q=Quit", (10, h_img - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Face Registration", processed)

            key = cv2.waitKey(1) & 0xFF

            if key == ord(' '):
                # 空格键：拍照录入
                if len(faces_info) == 0:
                    print("[提示] 未检测到人脸，请正对摄像头")
                    continue
                if len(faces_info) > 1:
                    print("[提示] 检测到多张人脸，请确保画面中只有一人")
                    continue

                # 触发拍照闪烁
                flash_frames = 3

                # 直接从InsightFace检测结果中提取特征
                face_obj = self.detector.get_face_obj(faces_info[0])
                embedding = self.extractor.extract(face_obj)

                if np.sum(np.abs(embedding)) < 1e-6:
                    print("[错误] 特征提取失败，请重试")
                    continue

                captured_embeddings.append(embedding)
                capture_count += 1
                print(f"[录入] 第 {capture_count}/{target_captures} 张采集成功")

                # 采集足够数量后，取平均特征向量保存
                if capture_count >= target_captures:
                    avg_embedding = np.mean(captured_embeddings, axis=0)
                    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
                    self.database.save_feature(name, avg_embedding)
                    print(f"\n[成功] {name} 的人脸特征已录入特征库！")

                    # 显示成功画面3秒
                    success_img = np.zeros((300, 500, 3), dtype=np.uint8)
                    cv2.putText(success_img, f"{name} Registered!", (50, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    cv2.putText(success_img, f"Captured {target_captures} photos", (50, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
                    cv2.putText(success_img, "Closing in 3s...", (50, 250),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                    cv2.imshow("Face Registration", success_img)
                    cv2.waitKey(3000)
                    break

            elif key == ord('q') or key == ord('Q'):
                if capture_count > 0:
                    avg_embedding = np.mean(captured_embeddings, axis=0)
                    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
                    self.database.save_feature(name, avg_embedding)
                    print(f"\n[成功] {name} 的人脸特征已录入特征库 (采集{capture_count}张)！")
                else:
                    print("\n[取消] 未采集任何人脸数据")
                break

        self._close_camera()

    def batch_register(self, image_dir):
        """批量人脸录入：从指定文件夹批量读取人脸图片并录入
        文件夹结构要求：image_dir/人名/图片.jpg
        参数:
            image_dir: 包含人脸图片的文件夹路径
        """
        if not os.path.exists(image_dir):
            logger.error(f"图片目录不存在: {image_dir}")
            print(f"[错误] 目录不存在: {image_dir}")
            return

        features_dict = {}
        for person_name in os.listdir(image_dir):
            person_dir = os.path.join(image_dir, person_name)
            if not os.path.isdir(person_dir):
                continue

            embeddings = []
            for img_file in os.listdir(person_dir):
                img_path = os.path.join(person_dir, img_file)
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    continue

                image = imread_chinese(img_path)
                if image is None:
                    continue

                processed = self.preprocessor.process(image)
                faces_info = self.detector.detect(processed)

                if len(faces_info) == 0:
                    print(f"  [跳过] {img_file} - 未检测到人脸")
                    continue

                face_obj = self.detector.get_face_obj(faces_info[0])
                embedding = self.extractor.extract(face_obj)

                if np.sum(np.abs(embedding)) > 1e-6:
                    embeddings.append(embedding)

            if embeddings:
                avg_embedding = np.mean(embeddings, axis=0)
                avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
                features_dict[person_name] = avg_embedding
                print(f"[批量录入] {person_name} - 采集{len(embeddings)}张，特征已提取")
            else:
                print(f"[批量录入] {person_name} - 无法提取有效特征")

        if features_dict:
            self.database.batch_save_features(features_dict)
            print(f"\n[成功] 批量录入完成，共 {len(features_dict)} 人")
        else:
            print("[提示] 未成功录入任何人脸")

    def recognize_realtime(self):
        """实时识别模式：打开摄像头，实时检测并识别人脸"""
        logger.info("开始实时识别模式")
        print(f"\n{'='*40}")
        print(f"  实时识别模式")
        print(f"  系统将自动检测并识别人脸")
        print(f"  按Q键退出识别模式")
        print(f"{'='*40}\n")

        if not self._open_camera():
            return

        prev_time = time.time()
        fps = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                logger.error("摄像头读取失败")
                break

            # 执行完整识别流水线
            processed, results = self._process_single_frame(frame)

            # 计算FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time

            # 绘制FPS和系统信息
            self.visualizer.draw_fps(processed, fps)
            registered_count = len(self.database.list_all_names())
            self.visualizer.draw_info_panel(processed, registered_count, MATCH_THRESHOLD)

            cv2.imshow("Face Recognition", processed)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break

        self._close_camera()
        logger.info("实时识别模式已退出")

    def recognize_image(self, image_path):
        """单张图片识别：对指定图片文件进行人脸识别
        参数:
            image_path: 图片文件路径
        """
        if not os.path.exists(image_path):
            print(f"[错误] 图片文件不存在: {image_path}")
            return

        image = imread_chinese(image_path)
        if image is None:
            print(f"[错误] 无法读取图片: {image_path}")
            return

        processed, results = self._process_single_frame(image)

        registered_count = len(self.database.list_all_names())
        self.visualizer.draw_info_panel(processed, registered_count, MATCH_THRESHOLD)

        print(f"\n识别结果 (共检测到 {len(results)} 张人脸):")
        for i, r in enumerate(results):
            match = r['match']
            liveness = r['liveness']
            print(f"  人脸{i + 1}: 姓名={match['name']}, "
                  f"置信度={match['confidence']}%, "
                  f"距离={match['distance']}, "
                  f"活体={'通过' if liveness['is_real'] else '未通过'}")

        cv2.imshow("Image Recognition", processed)
        print("\n按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def list_registered(self):
        """列出特征库中所有已注册的人名"""
        names = self.database.list_all_names()
        if not names:
            print("\n[提示] 特征库为空，请先录入人脸")
        else:
            print(f"\n已注册人员 (共{len(names)}人):")
            for i, name in enumerate(names, 1):
                print(f"  {i}. {name}")

    def delete_person(self, name):
        """从特征库中删除指定人员
        参数:
            name: 要删除的人名
        """
        success = self.database.delete_feature(name)
        if success:
            print(f"[成功] 已删除 {name}")
        else:
            print(f"[失败] 未找到 {name}")


def show_menu(registered_count=0):
    """显示主菜单
    参数:
        registered_count: 已注册人数，用于显示状态提示
    """
    print(f"\n{'='*55}")
    print(f"    纯人脸识别算法系统 v1.0")
    print(f"    InsightFace + ONNX Runtime | 特征库: {registered_count}人")
    print(f"{'='*55}")
    print(f"")
    print(f"  [录入]  1. 人脸录入 (摄像头采集)")
    print(f"  [识别]  2. 实时识别 (摄像头)")
    print(f"  [识别]  3. 图片识别 (指定图片文件)")
    print(f"  [录入]  4. 批量录入 (从文件夹导入)")
    print(f"  [管理]  5. 查看已注册人员")
    print(f"  [管理]  6. 删除已注册人员")
    print(f"  [帮助]  7. 使用说明")
    print(f"  [退出]  0. 退出系统")
    print(f"{'='*55}")

    if registered_count == 0:
        print(f"  >>> 首次使用？请先选 1 录入你的人脸，再选 2 识别 <<<")
    print(f"  >>> 完整操作流程: 录入人脸(1) -> 实时识别(2) <<<")


def show_help():
    """显示详细使用说明"""
    print(f"\n{'='*55}")
    print(f"              使用说明")
    print(f"{'='*55}")
    print(f"")
    print(f"  【快速上手 - 3步完成人脸识别】")
    print(f"")
    print(f"  第1步: 选择 1 -> 输入姓名 -> 对着摄像头按空格拍3张")
    print(f"  第2步: 选择 2 -> 摄像头自动识别已录入的人脸")
    print(f"  第3步: 识别结果会显示在画面上(姓名+置信度)")
    print(f"")
    print(f"  {'─'*50}")
    print(f"")
    print(f"  【功能1 - 人脸录入 (摄像头采集)】")
    print(f"    操作: 输入姓名 -> 摄像头弹出 -> 按空格拍照(3张) -> 自动保存")
    print(f"    提示: 请正对摄像头，光线充足，每次只录入一人")
    print(f"    快捷键: 空格=拍照  Q=退出")
    print(f"")
    print(f"  【功能2 - 实时识别 (摄像头)】")
    print(f"    操作: 摄像头弹出 -> 自动检测识别人脸 -> 结果显示在画面上")
    print(f"    提示: 需要先录入人脸才能识别，否则显示Unknown")
    print(f"    快捷键: Q=退出")
    print(f"")
    print(f"  【功能3 - 图片识别】")
    print(f"    操作: 输入图片路径 -> 自动检测识别 -> 结果显示在窗口")
    print(f"    示例: C:\\Users\\photo\\test.jpg")
    print(f"")
    print(f"  【功能4 - 批量录入 (从文件夹导入)】")
    print(f"    操作: 输入文件夹路径 -> 自动扫描子目录录入")
    print(f"    文件夹结构要求:")
    print(f"      图片文件夹/")
    print(f"        ├── 张三/")
    print(f"        │   ├── 1.jpg")
    print(f"        │   └── 2.jpg")
    print(f"        └── 李四/")
    print(f"            ├── 1.jpg")
    print(f"            └── 2.jpg")
    print(f"")
    print(f"  【功能5/6 - 人员管理】")
    print(f"    查看已注册人员列表 / 删除指定人员")
    print(f"")
    print(f"  {'─'*50}")
    print(f"")
    print(f"  【识别结果说明】")
    print(f"    绿色框 = 识别成功 (显示姓名+置信度)")
    print(f"    红色框 = 未知人脸 (未录入过，显示Unknown)")
    print(f"    黄色框 = 活体检测未通过 (可能是照片翻拍)")
    print(f"    置信度 = 匹配相似度百分比，越高越可靠")
    print(f"")
    print(f"  【技术参数】")
    print(f"    检测模型: SCRFD (InsightFace)")
    print(f"    特征模型: ArcFace (512维向量)")
    print(f"    匹配方式: 欧式距离 + 余弦相似度")
    print(f"    匹配阈值: {MATCH_THRESHOLD} (越小越严格)")
    print(f"    数据存储: MySQL数据库")
    print(f"{'='*55}")
    input("\n按回车键返回主菜单...")


def main():
    """系统主函数"""
    print(f"\n{'='*55}")
    print(f"    系统启动中，正在加载模型...")
    print(f"{'='*55}")

    system = FaceRecognitionSystem()

    while True:
        registered_count = len(system.database.list_all_names())
        show_menu(registered_count)
        choice = input("请选择操作 [0-7]: ").strip()

        if choice == '1':
            name = input("请输入姓名: ").strip()
            if name:
                system.register_face(name)
            else:
                print("[错误] 姓名不能为空")

        elif choice == '2':
            if registered_count == 0:
                print("\n[提示] 特征库为空！请先选择 1 录入人脸，再进行识别")
                continue
            system.recognize_realtime()

        elif choice == '3':
            path = input("请输入图片路径: ").strip().strip('"').strip("'")
            if not path:
                print("[错误] 路径不能为空")
                continue
            system.recognize_image(path)

        elif choice == '4':
            dir_path = input("请输入图片文件夹路径: ").strip().strip('"').strip("'")
            if not dir_path:
                print("[错误] 路径不能为空")
                continue
            system.batch_register(dir_path)

        elif choice == '5':
            system.list_registered()

        elif choice == '6':
            name = input("请输入要删除的姓名: ").strip()
            if name:
                system.delete_person(name)
            else:
                print("[错误] 姓名不能为空")

        elif choice == '7':
            show_help()

        elif choice == '0':
            print("\n[退出] 感谢使用人脸识别系统，再见！")
            break

        else:
            print("[错误] 无效选择，请输入 0-7")


if __name__ == "__main__":
    main()