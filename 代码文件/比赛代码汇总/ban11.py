import cv2
import time
import numpy as np
from pyzbar.pyzbar import decode
from pyzbar.pyzbar import ZBarSymbol

class Recognizer:
    def detect_screen(self, sharpened, img):
        edges = cv2.Canny(sharpened, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None, None

        max_contour = max(contours, key=cv2.contourArea)
        if max_contour is None:
            return None, None

        perimeter = cv2.arcLength(max_contour, True)
        approx = cv2.approxPolyDP(max_contour, 0.02 * perimeter, True)

        if len(approx) == 4:
            cv2.drawContours(img, [approx], 0, (0, 255, 0), 3)

        x, y, w, h = cv2.boundingRect(max_contour)
        center_x = x + w // 2
        center_y = y + h // 2

        return (center_x, center_y), (x, y, w, h)

    def determine_region_byScreen(self, qr_center, screen_center):
        qr_x, qr_y = qr_center
        screen_x, screen_y = screen_center

        if qr_x < screen_x:  # 左半区域
            return 1 if qr_y < screen_y else 3
        else:
            return 2 if qr_y < screen_y else 4

    def determine_region_byFrame(self, center, frame_size):
        center_x, center_y = center
        frame_center_x = frame_size[0] / 2
        frame_center_y = frame_size[1] / 2

        if center_x < frame_center_x and center_y < frame_center_y:
            return 1  # 左上
        elif center_x >= frame_center_x and center_y < frame_center_y:
            return 2  # 右上
        elif center_x < frame_center_x and center_y >= frame_center_y:
            return 3  # 左下
        else:
            return 4  # 右下

    def detect_code(self, frame, timeout=1):
        try:
            start_time = time.time()
            results_dict = {}
            reset_dict = {}
            frame_size = None  # 存储帧的尺寸
            last_frame_single = False  # 记录上一帧是否只识别到单个二维码

            while (time.time() - start_time) < timeout:
                img = frame

                # 如果是第一次循环，获取帧的尺寸
                if frame_size is None:
                    height, width = img.shape[:2]
                    frame_size = (width, height)

                # 图像预处理
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                h, s, v = cv2.split(hsv)
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                v_eq = clahe.apply(v)
                _, v_thresh = cv2.threshold(v_eq, 220, 255, cv2.THRESH_TRUNC)
                v_adjusted = cv2.addWeighted(v_eq, 0.7, v_thresh, 0.3, 0)

                s_enhanced = cv2.multiply(s, 1.5)
                s_enhanced = np.clip(s_enhanced, 0, 255).astype(np.uint8)

                enhanced_hsv = cv2.merge([h, s_enhanced, v_adjusted])
                enhanced_bgr = cv2.cvtColor(enhanced_hsv, cv2.COLOR_HSV2BGR)

                gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)
                denoised = cv2.fastNlMeansDenoising(gray, None, h=15, templateWindowSize=7, searchWindowSize=21)

                blurred = cv2.GaussianBlur(denoised, (5, 5), 0)
                sharpened = cv2.addWeighted(denoised, 1.5, blurred, -0.5, 0)

                # 使用pyzbar解码
                results = decode(sharpened, symbols=[ZBarSymbol.QRCODE])

                if results:
                    qr_centers = []  # 存储当前帧所有二维码的中心点
                    qr_data = []  # 存储二维码数据

                    for result in results:
                        # 获取二维码位置
                        points = result.polygon
                        if len(points) >= 4:
                            qr_x = sum(p.x for p in points) / 4
                            qr_y = sum(p.y for p in points) / 4
                            qr_centers.append((qr_x, qr_y))
                            qr_data.append(result.data.decode('utf-8'))

                    num_qr = len(qr_centers)

                    # 根据识别到的二维码数量采用不同策略
                    if num_qr >= 3:  # 3个或4个二维码
                        xs = [center[0] for center in qr_centers]
                        ys = [center[1] for center in qr_centers]
                        x_min, x_max = min(xs), max(xs)
                        y_min, y_max = min(ys), max(ys)
                        x_mid = (x_min + x_max) / 2
                        y_mid = (y_min + y_max) / 2

                        # 确定每个二维码的区域
                        for center, data in zip(qr_centers, qr_data):
                            x, y = center
                            if x < x_mid and y < y_mid:
                                region = 1  # 左上
                            elif x >= x_mid and y < y_mid:
                                region = 2  # 右上
                            elif x < x_mid and y >= y_mid:
                                region = 3  # 左下
                            else:
                                region = 4  # 右下
                            results_dict[region] = data

                    elif num_qr == 2:  # 2个二维码
                        (x1, y1), (x2, y2) = qr_centers
                        data1, data2 = qr_data
                        w, h = frame_size
                        screen_center_x = w / 2
                        screen_center_y = h / 2
                        # 计算坐标差值
                        dx = x2 - x1
                        dy = y2 - y1
                        slope = None

                        # 避免除以零，dx不为零时计算斜率
                        if abs(dx) > 1e-6:
                            slope = dy / dx

                        # 定义斜率阈值范围（接近1或-1）
                        slope_threshold = 0.7  # 允许±0.7的误差
                        is_diagonal1 = False  # 左上-右下（1和4）
                        is_diagonal2 = False  # 右上-左下（2和3）

                        # 判断是否为斜对角排列
                        if slope is not None:
                            # 斜率接近1（1±0.7）：左上-右下
                            if (1 - slope_threshold) <= slope <= (1 + slope_threshold):
                                is_diagonal1 = True

                            # 斜率接近-1（-1±0.7）：右上-左下
                            elif (-1 - slope_threshold) <= slope <= (-1 + slope_threshold):
                                is_diagonal2 = True

                        if is_diagonal1:
                            # 左上-右下：x小且y小的为区域1，x大且y大的为区域4
                            if (x1 < x2 and y1 < y2) or (x2 < x1 and y2 < y1):
                                # 确定哪个是左上（x小且y小）
                                if x1 < x2 and y1 < y2:
                                    results_dict[1] = data1
                                    results_dict[4] = data2
                                else:
                                    results_dict[1] = data2
                                    results_dict[4] = data1

                        elif is_diagonal2:
                            # 右上-左下：x大且y小的为区域2，x小且y大的为区域3
                            if (x1 > x2 and y1 < y2) or (x2 > x1 and y2 < y1):
                                if x1 > x2 and y1 < y2:
                                    results_dict[2] = data1
                                    results_dict[3] = data2
                                else:
                                    results_dict[2] = data2
                                    results_dict[3] = data1
                        else:
                            # 判断水平或垂直排列
                            x_diff = abs(x1 - x2)
                            y_diff = abs(y1 - y2)

                            if x_diff > y_diff:  # 水平排列
                                # 确定垂直区域
                                if (y1 + y2) / 2 < screen_center_y:
                                    zone = "TOP"  # 主要在上半区
                                else:
                                    zone = "BOTTOM"  # 主要在下半区

                                # 分配左右位置
                                if x1 < x2:
                                    left, right = data1, data2
                                else:
                                    left, right = data2, data1

                                # 结合垂直区域分配最终位置
                                if zone == "TOP":
                                    results_dict[1] = left  # 左上
                                    results_dict[2] = right  # 右上
                                else:
                                    results_dict[3] = left  # 左下
                                    results_dict[4] = right  # 右下

                            else:  # 垂直排列
                                # 确定水平区域
                                if (x1 + x2) / 2 < screen_center_x:
                                    zone = "LEFT"  # 主要在左半区
                                else:
                                    zone = "RIGHT"  # 主要在右半区

                                # 分配上下位置
                                if y1 < y2:
                                    top, bottom = data1, data2
                                else:
                                    top, bottom = data2, data1

                                # 结合水平区域分配最终位置
                                if zone == "LEFT":
                                    results_dict[1] = top  # 左上
                                    results_dict[3] = bottom  # 左下
                                else:
                                    results_dict[2] = top  # 右上
                                    results_dict[4] = bottom  # 右下

                    elif num_qr == 1:  # 1个二维码
                        center = qr_centers[0]
                        data = qr_data[0]

                        # 检查上一帧是否也是单个二维码
                        if last_frame_single:
                            # 上一帧也是单个二维码，跳过当前帧
                            continue

                        # 尝试检测显示屏边界框
                        qr_points = results[0].polygon
                        qr_width = max(p.x for p in qr_points) - min(p.x for p in qr_points)
                        qr_height = max(p.y for p in qr_points) - min(p.y for p in qr_points)
                        qr_area = qr_width * qr_height

                        screen_info = self.detect_screen(sharpened, img)
                        if screen_info is not None:
                            screen_center, (x, y, w, h) = screen_info
                            screen_area = w * h
                            if screen_area >= qr_area * 2.5:
                                region = self.determine_region_byScreen(center, screen_center)
                            else:
                                # 使用整个帧的中心点确定区域
                                region = self.determine_region_byFrame(center, frame_size)
                        else:
                            region = self.determine_region_byFrame(center, frame_size)

                        results_dict[region] = data

                    # 更新上一帧状态
                    last_frame_single = (num_qr == 1)

                # 输出当前帧结果
                for region in sorted(results_dict.keys()):
                    print(f"化验窗口：{region}  取药窗口：{results_dict[region]}")

        finally:
            return results_dict