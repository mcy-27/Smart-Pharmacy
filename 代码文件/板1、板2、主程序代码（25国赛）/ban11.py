import cv2
import time
import numpy as np
from dbr import BarcodeReader, EnumBarcodeFormat
from dbr import EnumImagePixelFormat

# 初始化许可证
BarcodeReader.init_license(
    "t0081YQEAAJ/V0yjQ94/ABe00xh9kpC8kjAkLY4f6tTpZzcfpx5X4m3Jw2+ycl2ab0BemLHBpgXjjuwGi7zv4KBI0hhzzytTvm877plwVKu32D0hs;t0083YQEAAJciUQFmw9xOyWUA6QxYcduEx5RdYoV+WLYeoRFosGexBt3skkiW5yhgyVcPgDNWh0XwM6U5EwDFNBwlL4AsVkz075vK+2ZopEVGB4bLSRQ=;t0083YQEAALCz85YmSZ1l7OcETho5hfJrlSIApfGWPmOFldoQ5eSCguzMRsX+fdrXi+9b1FZ/4b/yt2aRBMdxM3qc3RH7fKz9+6byvhkaaZHRAYYISRU=")
reader = BarcodeReader()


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

    def determine_region(self, qr_center, screen_center):

        qr_x, qr_y = qr_center
        screen_x, screen_y = screen_center

        if qr_x < screen_x:  # 左半区域
            return 1 if qr_y < screen_y else 3
        else:
            return 2 if qr_y < screen_y else 4

    def detect_code(self, timeout=2):
        cap = cv2.VideoCapture(0)
        try:
            start_time = time.time()
            results_dict = {}
            frame_size = None  # 存储帧的尺寸

            while (time.time() - start_time) < timeout:
                ret, img = cap.read()
                if not ret:
                    break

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

                settings = reader.get_runtime_settings()
                settings.barcode_format_ids = EnumBarcodeFormat.BF_QR_CODE
                settings.expected_barcodes_count = 4  # 设置为最大可能数量
                settings.return_partial_barcode = 1
                reader.update_runtime_settings(settings)

                # 解码
                results = reader.decode_buffer(sharpened, image_pixel_format=EnumImagePixelFormat.IPF_GRAYSCALED)

                if results:
                    qr_centers = []  # 存储当前帧所有二维码的中心点
                    qr_data = []  # 存储二维码数据

                    for result in results:
                        localization = result.localization_result
                        points = localization.localization_points
                        qr_x = sum(p[0] for p in points) / 4
                        qr_y = sum(p[1] for p in points) / 4
                        qr_centers.append((qr_x, qr_y))
                        qr_data.append(result.barcode_text)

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

                        center1, center2 = qr_centers

                        data1, data2 = qr_data

                        w, h = frame_size

                        screen_center_x = w / 2

                        screen_center_y = h / 2

                        # 判断排列方向

                        x_diff = abs(center1[0] - center2[0])

                        y_diff = abs(center1[1] - center2[1])

                        if x_diff > y_diff:  # 水平排列

                            # 确定垂直区域（关键修改）

                            if (center1[1] + center2[1]) / 2 < screen_center_y:

                                zone = "TOP"  # 主要在上半区

                            else:

                                zone = "BOTTOM"  # 主要在下半区

                            # 分配左右位置

                            if center1[0] < center2[0]:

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

                            # 确定水平区域（关键修改）

                            if (center1[0] + center2[0]) / 2 < screen_center_x:

                                zone = "LEFT"  # 主要在左半区

                            else:

                                zone = "RIGHT"  # 主要在右半区

                            # 分配上下位置

                            if center1[1] < center2[1]:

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


                    elif num_qr == 1:  # 1个二维码，先尝试检测显示屏边界框
                        center = qr_centers[0]
                        data = qr_data[0]

                        qr_points = results[0].localization_result.localization_points
                        qr_width = max(p[0] for p in qr_points) - min(p[0] for p in qr_points)
                        qr_height = max(p[1] for p in qr_points) - min(p[1] for p in qr_points)
                        qr_area = qr_width * qr_height

                        screen_info = self.detect_screen(sharpened, img)
                        if screen_info is not None:
                            screen_center, (x, y, w, h) = screen_info
                            screen_area = w * h
                            if screen_area >= qr_area * 2.5:
                                region = self.determine_region(center, screen_center)
                            else:
                                if center[1] < frame_size[1] / 2:
                                    region = 1
                                else:
                                    region = 3
                        else:
                            # 车头左偏时，只可能是区域1或3
                            if center[1] < frame_size[1] / 2:
                                region = 1  # 左上
                            else:
                                region = 3  # 左下

                        results_dict[region] = data

                    # 输出结果
                    for region in sorted(results_dict.keys()):
                        print(f"化验窗口：{region}  取药窗口：{results_dict[region]}")
                else:
                    print("未检测到二维码")

            return results_dict
        finally:
            cap.release()
