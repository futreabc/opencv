import json
import numpy as np
import pymysql
from datetime import datetime
from config import (
    MYSQL_HOST, MYSQL_PORT, MYSQL_USER, MYSQL_PASSWORD,
    MYSQL_DATABASE, MYSQL_CHARSET, FACE_FEATURE_DIM
)


class Database:
    """数据存储模块：基于MySQL管理人脸特征库和识别日志

    数据库表结构：
      face_features  - 人脸特征表 (id, name, embedding JSON, create_time)
      recognition_log - 识别日志表 (id, name, confidence, distance, log_time)
    """

    def __init__(self):
        """初始化数据库连接并自动建表"""
        self.conn = None
        self._connect()
        self._create_tables()

    def _connect(self):
        """建立MySQL数据库连接
        如果数据库不存在则自动创建
        """
        try:
            temp_conn = pymysql.connect(
                host=MYSQL_HOST,
                port=MYSQL_PORT,
                user=MYSQL_USER,
                password=MYSQL_PASSWORD,
                charset=MYSQL_CHARSET
            )
            with temp_conn.cursor() as cursor:
                cursor.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{MYSQL_DATABASE}` "
                    f"DEFAULT CHARACTER SET {MYSQL_CHARSET}"
                )
            temp_conn.close()
            print(f"[数据库] 数据库 '{MYSQL_DATABASE}' 已就绪")
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 创建数据库失败: {e}")
            print("[提示] 请检查MySQL服务是否启动，以及config.py中的连接配置是否正确")
            return

        try:
            self.conn = pymysql.connect(
                host=MYSQL_HOST,
                port=MYSQL_PORT,
                user=MYSQL_USER,
                password=MYSQL_PASSWORD,
                database=MYSQL_DATABASE,
                charset=MYSQL_CHARSET,
                autocommit=True
            )
            print("[数据库] MySQL连接成功")
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 连接MySQL失败: {e}")
            self.conn = None

    def _create_tables(self):
        """自动创建所需的数据表（如果不存在）
        face_features表：存储人名和对应的128维特征向量(JSON格式)
        recognition_log表：存储每次识别的日志记录
        """
        if self.conn is None:
            return

        create_face_table = """
        CREATE TABLE IF NOT EXISTS `face_features` (
            `id` INT AUTO_INCREMENT PRIMARY KEY,
            `name` VARCHAR(100) NOT NULL UNIQUE COMMENT '人名(唯一)',
            `embedding` JSON NOT NULL COMMENT '128维特征向量(JSON数组)',
            `create_time` DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '录入时间'
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='人脸特征库'
        """

        create_log_table = """
        CREATE TABLE IF NOT EXISTS `recognition_log` (
            `id` INT AUTO_INCREMENT PRIMARY KEY,
            `name` VARCHAR(100) NOT NULL COMMENT '识别结果姓名',
            `confidence` FLOAT DEFAULT 0 COMMENT '匹配置信度',
            `distance` FLOAT DEFAULT 0 COMMENT '欧式距离',
            `log_time` DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '识别时间'
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='识别日志'
        """

        try:
            with self.conn.cursor() as cursor:
                cursor.execute(create_face_table)
                cursor.execute(create_log_table)
            print("[数据库] 数据表已就绪")
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 建表失败: {e}")

    def _ensure_connection(self):
        """确保数据库连接可用，断线自动重连"""
        if self.conn is None:
            self._connect()
            return self.conn is not None
        try:
            with self.conn.cursor() as cursor:
                cursor.execute("SELECT 1")
            return True
        except pymysql.MySQLError:
            print("[数据库] 连接已断开，尝试重连...")
            try:
                self.conn.ping(reconnect=True)
                return True
            except pymysql.MySQLError:
                self._connect()
                return self.conn is not None

    def save_feature(self, name, embedding):
        """将一个人的人脸特征向量保存到MySQL特征表
        如果该人名已存在，则更新特征；否则插入新记录
        参数:
            name: 人名
            embedding: 128维特征向量 (numpy数组)
        """
        if not self._ensure_connection():
            print("[数据库错误] 无法保存，数据库未连接")
            return

        embedding_json = json.dumps(embedding.tolist() if isinstance(embedding, np.ndarray) else embedding)

        sql = """
        INSERT INTO `face_features` (`name`, `embedding`)
        VALUES (%s, %s)
        ON DUPLICATE KEY UPDATE `embedding` = VALUES(`embedding`), `create_time` = CURRENT_TIMESTAMP
        """
        try:
            with self.conn.cursor() as cursor:
                cursor.execute(sql, (name, embedding_json))
            print(f"[存储] 已保存 {name} 的人脸特征到MySQL")
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 保存特征失败: {e}")

    def load_all_features(self):
        """从MySQL加载所有人脸特征
        返回:
            database: 字典 {人名: 128维特征列表}
        """
        if not self._ensure_connection():
            return {}

        sql = "SELECT `name`, `embedding` FROM `face_features`"
        try:
            with self.conn.cursor(pymysql.cursors.DictCursor) as cursor:
                cursor.execute(sql)
                rows = cursor.fetchall()
            database = {}
            for row in rows:
                database[row['name']] = json.loads(row['embedding'])
            return database
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 加载特征失败: {e}")
            return {}

    def get_feature(self, name):
        """获取指定人名的特征向量
        参数:
            name: 人名
        返回:
            embedding: 128维特征向量 (numpy数组)，不存在则返回None
        """
        if not self._ensure_connection():
            return None

        sql = "SELECT `embedding` FROM `face_features` WHERE `name` = %s"
        try:
            with self.conn.cursor() as cursor:
                cursor.execute(sql, (name,))
                result = cursor.fetchone()
            if result:
                return np.array(json.loads(result[0]))
            return None
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 查询特征失败: {e}")
            return None

    def delete_feature(self, name):
        """从特征库中删除指定人名的特征
        参数:
            name: 人名
        返回:
            success: 是否删除成功
        """
        if not self._ensure_connection():
            return False

        sql = "DELETE FROM `face_features` WHERE `name` = %s"
        try:
            with self.conn.cursor() as cursor:
                affected = cursor.execute(sql, (name,))
            if affected > 0:
                print(f"[存储] 已从特征库删除 {name}")
                return True
            else:
                print(f"[存储] 特征库中未找到 {name}")
                return False
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 删除特征失败: {e}")
            return False

    def list_all_names(self):
        """列出特征库中所有已注册的人名
        返回:
            names: 人名列表
        """
        if not self._ensure_connection():
            return []

        sql = "SELECT `name` FROM `face_features` ORDER BY `create_time`"
        try:
            with self.conn.cursor() as cursor:
                cursor.execute(sql)
                rows = cursor.fetchall()
            return [row[0] for row in rows]
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 查询人名列表失败: {e}")
            return []

    def save_log(self, name, confidence, distance):
        """保存一次识别日志记录到MySQL
        参数:
            name: 识别结果姓名
            confidence: 匹配置信度
            distance: 欧式距离
        """
        if not self._ensure_connection():
            return

        sql = """
        INSERT INTO `recognition_log` (`name`, `confidence`, `distance`)
        VALUES (%s, %s, %s)
        """
        try:
            with self.conn.cursor() as cursor:
                cursor.execute(sql, (name, float(confidence), float(distance)))
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 保存日志失败: {e}")

    def load_logs(self, limit=100):
        """从MySQL读取最近的识别日志
        参数:
            limit: 最多读取的条目数
        返回:
            logs: 日志列表，每条是字典格式
        """
        if not self._ensure_connection():
            return []

        sql = """
        SELECT `name`, `confidence`, `distance`, `log_time`
        FROM `recognition_log`
        ORDER BY `log_time` DESC
        LIMIT %s
        """
        try:
            with self.conn.cursor(pymysql.cursors.DictCursor) as cursor:
                cursor.execute(sql, (limit,))
                rows = cursor.fetchall()
            logs = []
            for row in rows:
                logs.append({
                    'timestamp': row['log_time'].strftime("%Y-%m-%d %H:%M:%S"),
                    'name': row['name'],
                    'confidence': str(row['confidence']),
                    'distance': str(row['distance'])
                })
            return logs
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 读取日志失败: {e}")
            return []

    def batch_save_features(self, features_dict):
        """批量保存多人的人脸特征到MySQL
        参数:
            features_dict: 字典 {人名: 128维特征向量}
        """
        if not self._ensure_connection():
            return

        sql = """
        INSERT INTO `face_features` (`name`, `embedding`)
        VALUES (%s, %s)
        ON DUPLICATE KEY UPDATE `embedding` = VALUES(`embedding`), `create_time` = CURRENT_TIMESTAMP
        """
        try:
            with self.conn.cursor() as cursor:
                for name, embedding in features_dict.items():
                    embedding_json = json.dumps(
                        embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
                    )
                    cursor.execute(sql, (name, embedding_json))
            print(f"[存储] 已批量保存 {len(features_dict)} 人的特征到MySQL")
        except pymysql.MySQLError as e:
            print(f"[数据库错误] 批量保存失败: {e}")

    def close(self):
        """关闭数据库连接"""
        if self.conn is not None:
            self.conn.close()
            self.conn = None
            print("[数据库] MySQL连接已关闭")

    def __del__(self):
        """析构时自动关闭连接"""
        self.close()