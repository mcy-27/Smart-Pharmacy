import cv2
import time
import numpy as np
from dbr import BarcodeReader, EnumBarcodeFormat
from dbr import EnumImagePixelFormat
import ban11
import threading
import queue


class USBCamera:
    def __init__(self, src=0, width=640, height=480, fps=30):
        """
        初始化摄像头
        :param src: 摄像头设备号/URL
        :param width: 采集宽度
        :param height: 采集高度
        :param fps: 帧率
        """
        self.frame_queue = queue.Queue(maxsize=1)  # 帧缓冲区（只保留最新帧）
        self.lock = threading.Lock()  # 修正：使用threading.Lock()
        self.running = False
        self.cap = None


        # 摄像头参数配置
        self.src = src
        self.width = width
        self.height = height
        self.fps = fps

        # 启动采集线程
        self.thread = threading.Thread(target=self._capture_thread, daemon=True)
        self.thread.start()

        # 等待首帧就绪
        while self.frame_queue.empty():
            time.sleep(0.01)

    def _capture_thread(self):
        """摄像头采集线程核心逻辑"""
        self.running = True
        self.cap = cv2.VideoCapture(self.src)

        # 关键参数配置
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("摄像头断连，尝试重连...")
                self._reconnect()
                continue

            # 线程安全更新帧
            with self.lock:
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put(frame)

    def _reconnect(self):
        """断连重试逻辑"""
        if self.cap:
            self.cap.release()
        time.sleep(1)
        self.cap = cv2.VideoCapture(self.src)
        if not self.cap.isOpened():
            raise RuntimeError("摄像头重连失败")

    def read(self, timeout=2.0):
        """带超时的帧获取"""
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def release(self):
        """释放资源"""
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1)
        if self.cap:
            self.cap.release()


camera = USBCamera(src=0, width=640, height=480, fps=30)
time.sleep(1)

detect = ban11.Recognizer()
frame = camera.read()
time1 = time.time()
b1result = detect.detect_code(frame)
while b1result == {}:
    print("进入重试状态")
    time1 = time.time()
    frame = camera.read()
    b1result = detect.detect_code(frame)

time2 = time.time()
print(f"处理完成，耗时: {time2 - time1:.2f}秒")
priority_order = ['ABC', 'AB', 'AC', 'BC', 'A', 'B', 'C']

# 按照优先级顺序对字典进行排序
sorted_items = sorted(
    b1result.items(),
    key=lambda item: priority_order.index(item[1])  # 根据值在priority_order中的索引排序
)

# 重新构建排序后的字典（Python 3.7+ 字典会保持插入顺序）
b1result = dict(sorted_items)

print(f"Final b1result result is {b1result}")
