import rospy
import yaml
import time
import cv2
import numpy as np
from geometry_msgs.msg import PoseStamped
from move_base_msgs.msg import MoveBaseActionFeedback
import os
import math
from PIL import Image
import ban11
import ban22
from dbr import BarcodeReader
from dbr import EnumImagePixelFormat
import socket
import threading
import ast
import json
import random
import select
import struct

# 全局配置
HOST = '0.0.0.0'
PORT = 9999
REMOTE_HOST = '192.168.1.185'
REMOTE_PORT = 9999
REMOTE_HOST1 = '192.168.1.175'
REMOTE_PORT1 = 9998
HEARTBEAT_INTERVAL = 5  # 心跳间隔（秒）



# 共享数据
local_flags = {"flag1": 0, "flag2": 0, "flag3": 0}
global_data = {}
lock = threading.Lock()

# 长连接管理
connection_pool = {}  # 存储活跃连接 {addr: socket}


def handle_client(client_socket, addr):
    """处理客户端长连接"""
    global local_flags, global_data
    connection_pool[addr] = client_socket
    print(f"[Connection] {addr} 已连接")

    while True:
        try:
            # 非阻塞接收（超时1秒）
            ready = select.select([client_socket], [], [], 1)
            if ready[0]:
                data = client_socket.recv(1024).decode('utf-8')
                if not data:
                    break  # 连接关闭

                with lock:
                    if ':' in data and len(data.split(':')) == 2:
                        key, value = data.split(':')
                        local_flags[key] = int(value)
                        print(f"[Update] {key} = {value}")
                        client_socket.send("ACK".encode('utf-8'))

                    elif data.startswith('GLOBAL:'):
                        try:
                            new_data = json.loads(data[7:])
                            global_data = {int(k): v for k, v in new_data.items()}
                            print(f"[Data] 更新全局数据: {global_data}")
                            client_socket.send("ACK".encode('utf-8'))
                        except json.JSONDecodeError:
                            client_socket.send("ERROR: Invalid format".encode('utf-8'))

                    elif data.startswith('IMAG'):
                        try:
                            size_data = client_socket.recv(4)
                            image_size = struct.unpack('!I', size_data)[0]
                            received = 0
                            image_data = b''
                            while received < image_size:
                                chunk = client_socket.recv(min(4096, image_size - received))
                                if not chunk:
                                    break
                                image_data += chunk
                                received += len(chunk)
                            # 保存临时图片文件
                            temp_file = f"frame.jpg"

                            with open(temp_file, 'wb') as f:
                                f.write(image_data)
                            print(f"[Image] Received {image_size} bytes image, saved as {temp_file}")
                            # 处理图片并返回结果
                            try:

                                result = (temp_file)  # 调用图片处理函数

                                client_socket.send(f"RESULT:{result}".encode('utf-8'))

                            except Exception as e:

                                client_socket.send(f"ERROR: Processing failed - {str(e)}".encode('utf-8'))

                        except Exception as e:

                            client_socket.send(f"ERROR: {str(e)}".encode('utf-8'))

        except (ConnectionResetError, BrokenPipeError):
            break
        except Exception as e:
            print(f"[Error] {addr}: {str(e)}")
            break

    # 清理连接
    client_socket.close()
    connection_pool.pop(addr, None)
    print(f"[Connection] {addr} 已断开")


def start_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(10)
    print(f"Server listening on port {PORT}")

    while True:
        try:
            client_socket, addr = server.accept()
            print(f"Accepted connection from {addr}")

            # 确保传递两个参数
            client_handler = threading.Thread(
                target=handle_client,
                args=(client_socket, addr),  # 关键修改处
                daemon=True
            )
            client_handler.start()

        except socket.timeout:
            print("等待连接超时，继续监听...")
            continue
        except Exception as e:
            print(f"服务器错误: {e}")
            break


def keepalive_sender():
    """心跳包发送线程"""
    while True:
        time.sleep(HEARTBEAT_INTERVAL)
        with lock:
            dead_connections = []
            for addr, sock in connection_pool.items():
                try:
                    sock.send("HEARTBEAT".encode('utf-8'))
                except:
                    dead_connections.append(addr)

            # 清理失效连接
            for addr in dead_connections:
                connection_pool.pop(addr, None)


def send_flag_update(flag_key, flag_value):
    """发送标志位更新（长连接版）"""
    while True:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.connect((REMOTE_HOST, REMOTE_PORT))
                sock.settimeout(5)
                while True:
                    sock.send(f"{flag_key}:{flag_value}".encode('utf-8'))
                    response = sock.recv(1024).decode('utf-8')
                    if response == "ACK":
                        print(f"[Send] {flag_key}={flag_value} 成功")
                        return True
                    time.sleep(1)
        except Exception as e:
            print(f"[Retry] 发送失败: {e}, 5秒后重试...")
            time.sleep(5)


def send_global_data(data_dict):
    """发送全局数据（长连接版）"""
    while True:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.connect((REMOTE_HOST, REMOTE_PORT))
                sock.settimeout(5)
                sock.send(("GLOBAL:" + json.dumps(data_dict)).encode('utf-8'))
                response = sock.recv(1024).decode('utf-8')
                if response == "ACK":
                    print("[Data] 全局数据发送成功")
                    return True
        except Exception as e:
            print(f"[Retry] 数据发送失败: {e}, 5秒后重试...")
            time.sleep(5)


def send_image_bytes(image_bytes, mode='IMAG'):
    """发送图片字节数据并接收结果
    Args:
        image_bytes: 图片字节数据
        mode: 'IMAG'或'LIST'，指定处理模式
    Returns:
        字典形式的结果
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.connect((REMOTE_HOST1, REMOTE_PORT1))
        sock.settimeout(10)

        # 发送类型标识和大小
        sock.send(mode.encode() if isinstance(mode, str) else mode)
        sock.send(struct.pack('!I', len(image_bytes)))

        # 发送图片数据
        sock.sendall(image_bytes)

        # 接收处理结果
        response = sock.recv(4096).decode('utf-8')

        if response.startswith('RESULT1:'):
            result = response[8:]
            return result

        elif response.startswith('RESULT2:'):
            try:
                return json.loads(response[8:])
            except json.JSONDecodeError:
                return {"status": "error", "message": "Invalid response format"}
        return {"status": "error", "message": response}


# 加载发点的文件获取点的全部信息
def load_waypoints(filename):
    with open(filename, 'r') as file:
        waypoints = yaml.safe_load(file)
    return waypoints


# 1 血常规 2 体液 3 免疫 4 激素
def play_audio(aunum):
    # 基础路径模板
    base_path = "/home/EPRobot/mp31/{}.mp3"
    audio_files = {}

    # 1-12：格式 [窗口号]_[样本数]
    for win_num in range(1, 5):  # 4种样本（对应4个窗口），1-4
        for sam_num in range(1, 4):  # 每种样本有可能取到1，2，3个
            num = (win_num - 1) * 3 + sam_num
            audio_files[num] = base_path.format(f"{win_num}_{sam_num}")

    # 13-40：区域_取到的样本类型
    regions = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']
    types = ['jmx', 'ty', 'zz', 'xj']
    for type_idx, samp_name in enumerate(types, start=0):  # A_jmx
        for region_idx, region in enumerate(regions, start=0):
            num = 13 + type_idx * 7 + region_idx  # 每个样本类型占7个编号
            audio_files[num] = base_path.format(f"{region}_{samp_name}")

    # 41-45
    other_cases = {
        41: "hyk",
        42: "hynk",
        43: "jsk",
        44: "jsnk",
        45: "myk",
        46: "mynk",
        47: "tyk",
        48: "tynk",
        49: "xcgk",
        50: "xcgnk",
    }
    for num, name in other_cases.items():
        audio_files[num] = base_path.format(name)

    # 检查 aunum 是否在 audio_files 中
    if aunum in audio_files:
        audio_file = audio_files[aunum]
        os.system(f'mpg123 {audio_file}')  # 播放音频
    else:
        print("Invalid audio number:", aunum)  # 无效音频编号


class TargetStatus:
    def __init__(self):
        self.reached = False
        self.target_pose = None
        self.current_pose = None
        self.distance_threshold = 0.15  # 设置合适的距离阈值

    def update_current_pose(self, current_pose):
        self.current_pose = current_pose
        if self.target_pose:
            distance = self.calculate_distance(self.current_pose, self.target_pose)
            # rospy.loginfo(f"Current Distance to Target: {distance:.2f} meters")
            if distance < self.distance_threshold:
                self.reached = True

    def set_target_pose(self, target_pose):
        self.target_pose = target_pose
        self.reached = False  # 每次设置新目标时重置 reached 标志位

    @staticmethod
    def calculate_distance(pose1, pose2):
        dx = pose1.position.x - pose2.position.x
        dy = pose1.position.y - pose2.position.y
        return math.sqrt(dx * dx + dy * dy)


def feedback_callback(data, target_status):
    target_status.update_current_pose(data.feedback.base_position.pose)
    # 仍然可以根据需要更新当前位置


def navigate_to_point(waypoint, turtle_vel_pub, target_status):
    mypose = PoseStamped()
    mypose.header.frame_id = 'map'
    mypose.pose.position.x = waypoint['x']
    mypose.pose.position.y = waypoint['y']
    mypose.pose.position.z = waypoint['z']
    mypose.pose.orientation.x = waypoint['qx']
    mypose.pose.orientation.y = waypoint['qy']
    mypose.pose.orientation.z = waypoint['qz']
    mypose.pose.orientation.w = waypoint['qw']

    target_status.set_target_pose(mypose.pose)

    # 发布目标点
    turtle_vel_pub.publish(mypose)

    # 等待目标到达
    while not target_status.reached:
        rospy.sleep(0.2)  # 等待机器人到达目标点

    rospy.loginfo("Navigation to waypoint completed.")


def main():
    rospy.init_node('pubposetwo')
    target_status = TargetStatus()
    rospy.Subscriber('/move_base/feedback', MoveBaseActionFeedback, feedback_callback, target_status)
    turtle_vel_pub = rospy.Publisher('move_base_simple/goal', PoseStamped, queue_size=1)
    rospy.sleep(1)  # 非常重要！
    server_thread = threading.Thread(target=start_server)
    server_thread.daemon = True
    server_thread.start()

    heartbeat_thread = threading.Thread(target=keepalive_sender)
    heartbeat_thread.daemon = True
    heartbeat_thread.start()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 缓冲区最小化
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # 关闭自动对焦（减少延迟）

    time.sleep(1)

    waypoints = load_waypoints("waypoints.yaml")
    rospy.loginfo("Loaded {} waypoints.".format(len(waypoints)))
    global global_data
    ban2_cnt = 0

    # 开始识别
    try:
        while True:
            # print("flag1 {} ".format(local_flags['flag1']))
            # print("flag2 {} ".format(local_flags['flag2']))
            if local_flags['flag2']:
                local_flags['flag2'] = 0
                navigate_to_point(waypoints[8], turtle_vel_pub, target_status)  # 回到原点
                time.sleep(1)
            if local_flags['flag1']:
                local_flags['flag1'] = 0
                if local_flags['flag3']:
                    local_flags['flag3'] = 0

                    # 此时车在原点无法正确识别二维码，所以第一次直接发到识别点开始识别
                    navigate_to_point(waypoints[13], turtle_vel_pub, target_status)  # 修改home点靠近识别板一点
                    time.sleep(0.5)
                    rospy.loginfo("Arrive at the identification board one")
                    # 打开摄像头进行二维码识别
                    cap.grab()
                    ret, frame = cap.read()
                    # frame = camera.read()
                    time1 = time.time()
                    ret, encoded = cv2.imencode('.jpg', frame)
                    if ret:
                        # 发送图片
                        response = send_image_bytes(encoded.tobytes(), mode='LIST')

                        # 转换结果格式
                        if response.get('status') == 'success':
                            # 将 [{'id':1, 'code':'A'}, ...] 转换为 {1:'A', ...}
                            b1result = {item['id']: item['code'] for item in response['data']}
                            print(f"检测结果: {b1result}")
                        else:
                            print(f"检测失败: {response.get('message', '未知错误')}")
                            b1result = {}

                        # print("Processing result:", result)
                        # cv2.imwrite(r'frame.png', frame)
                        # b2result = ban22.detect(frame)
                        print(f"b1result结果为:{b1result}")
                        time2 = time.time()
                        print(f"处理完成，耗时: {time2 - time1:.2f}秒")

                    while b1result == {}:
                        print("进入重试状态")
                        cap.grab()
                        ret, frame = cap.read()
                        if ret:
                            ret, encoded = cv2.imencode('.jpg', frame)
                            if ret:
                                # 发送图片
                                response = send_image_bytes(encoded.tobytes(), mode='LIST')

                                # 转换结果格式
                                if response.get('status') == 'success':
                                    # 将 [{'id':1, 'code':'A'}, ...] 转换为 {1:'A', ...}
                                    b1result = {item['id']: item['code'] for item in response['data']}
                                    print(f"检测结果: {b1result}")
                                else:
                                    print(f"检测失败: {response.get('message', '未知错误')}")
                                    b1result = {}
                        time.sleep(0.5)  # 重试间隔
                    time2 = time.time()
                    print(f"处理完成，耗时: {time2 - time1:.2f}秒")

                    priority_order = ['ABC', 'AB', 'AC', 'BC', 'A', 'B', 'C']
                    # 按照优先级顺序对字典进行排序
                    sorted_items = sorted(
                        b1result.items(),
                        key=lambda item: priority_order.index(item[1])  # 根据值在priority_order中的索引排序
                    )

                    # 重新构建排序后的字典
                    b1result = dict(sorted_items)

                    print(f"Final b1result result is {b1result}")
                    if b1result:  # result键表示字母，值表示窗口号
                        # point_number表示的是窗口号(1 2 3 4)，不是点位，也就是这里既得到的是要配送的窗口号，同时也知道要拿的是什么样本
                        point_type = ''
                        point_number = 0

                        for region, content in b1result.items():
                            point_type = content
                            point_number = region
                            break

                    region_list = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']
                    if point_type in region_list:
                        # 配置导航顺序、目标点索引和音频编号的映射关系
                        order_map = {
                            # A-0,B-1,C-2
                            'A': [('A', 4, 0)],
                            'B': [('B', 5, 1)],
                            'C': [('C', 6, 2)],
                            'AB': [('A', 4, 0), ('B', 5, 1)],  # 先走C,再走A,再走B
                            'BC': [('C', 6, 2), ('B', 5, 1)],
                            'AC': [('C', 6, 2), ('A', 4, 0)],
                            'ABC': [('C', 6, 2), ('A', 4, 0), ('B', 5, 1)]
                        }

                        first_key = next(iter(b1result))
                        print(f"删除结果: {first_key}:{b1result[first_key]}")
                        del b1result[first_key]
                        if b1result == {}:
                            send_flag_update("flag3", 1)  # 发送标志位更新
                            print(r"上传结果: {}")
                        else:
                            if send_global_data(b1result):  # 发送成功后再更新
                                global_data = b1result
                                print(f"上传结果: {global_data}")
                else:
                    b1result = global_data
                    if b1result:
                        for region, content in b1result.items():
                            point_type = content
                            point_number = region
                            break

                    region_list = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']
                    if point_type in region_list:
                        # 配置导航顺序、目标点索引和音频编号的映射关系
                        order_map = {
                            # A-0,B-1,C-2
                            'A': [('A', 4, 0)],
                            'B': [('B', 5, 1)],
                            'C': [('C', 6, 2)],
                            'AB': [('A', 4, 0), ('B', 5, 1)],  # 先走C,再走A,再走B
                            'BC': [('C', 6, 2), ('B', 5, 1)],
                            'AC': [('C', 6, 2), ('A', 4, 0)],
                            'ABC': [('C', 6, 2), ('A', 4, 0), ('B', 5, 1)]
                        }

                        first_key = next(iter(b1result))
                        print(f"删除结果: {first_key}:{b1result[first_key]}")
                        del b1result[first_key]
                        if b1result == {}:
                            send_flag_update("flag3", 1)  # 发送标志位更新
                            print(r"上传结果: {}")
                        else:
                            if send_global_data(b1result):  # 发送成功后再更新
                                global_data = b1result
                                print(f"上传结果: {global_data}")

                navigate_to_point(waypoints[7], turtle_vel_pub, target_status)  # 先到缓冲点
                time.sleep(0.5)
                rospy.loginfo("Navigating to waypoint {}".format(point_type))

                # 此时已经到达缓冲点，这里双车逻辑要发送第一个标志位给2号车使其从起点后面的点到达起点
                send_flag_update("flag2", 1)

                # 注意这里是个循环，先执行循环的是离起点更近的点（地图上看是CAB），这样不用回头走。比如是ABC，那么循环就要执行三次，也就是走了三个点，播了三次语音
                sample_num = 0  # 记录取了多少样本
                for point_info in order_map[point_type]:
                    point_name, waypoint_idx, audio_idx = point_info
                    if point_type == 'ABC' and point_name == 'A':
                        navigate_to_point(waypoints[waypoint_idx], turtle_vel_pub, target_status)
                        time.sleep(2)
                    elif point_name == 'B':
                        navigate_to_point(waypoints[waypoint_idx], turtle_vel_pub, target_status)
                        time.sleep(0.1)
                    else:
                        navigate_to_point(waypoints[waypoint_idx], turtle_vel_pub, target_status)
                        time.sleep(1.2)
                    rospy.loginfo("Arrived to {} point".format(point_name))
                    # 13-40（4 * 7）
                    # num = 13 + type_idx * 7 + region_idx
                    # audio_id就是region_idx，type_idx是样本类型，也就是point_number-1
                    if audio_idx is not None:  # 新增条件判断
                        sample_num += 1
                # 已经知道了point_type，可以利用。region_list.index(point_type)得到索引，也就是region_idx
                if sample_num == 1:
                    play_audio(13 + (point_number - 1) * 7 + audio_idx)
                else:
                    play_audio(13 + (point_number - 1) * 7 + region_list.index(point_type))

                # 执行完后发到ABC区域与识别板2之间的缓冲点
                # navigate_to_point(waypoints[10], turtle_vel_pub, target_status)  # ABC区域与识别板2之间的缓冲点

                # 发到识别板2的部分开始识别板2的处理
                navigate_to_point(waypoints[9], turtle_vel_pub, target_status)  # Navigate to 9th waypoint
                rospy.loginfo("Arrived AnswerPoint Successfully")

                if ban2_cnt < 5:
                    ban2_cnt += 1
                    time.sleep(0.3)
                    time1 = time.time()
                    cap.grab()
                    time.sleep(0.01)
                    ret, frame = cap.read()
                    frame = frame[60:280, 20:620]
                    ret, encoded = cv2.imencode('.jpg', frame)
                    #cv2.imwrite(r'frame.png', frame)
                    if ret:
                        # 发送图片
                        b2result = send_image_bytes(encoded.tobytes())
                        if b2result == "why":
                            b2result = None
                        # print("Processing result:", result)
                        # cv2.imwrite(r'frame.png', frame)
                        # b2result = ban22.detect(frame)
                        print(f"b2result结果为:{b2result}")
                        time2 = time.time()
                        print(f"处理完成，耗时: {time2 - time1:.2f}秒")

                    # b2result = "hyk“
                    # point_number = 1：静脉血 -> xcg血常规，point_number = 2：唾液 -> ty体液
                    # point_number = 3：组织 -> my免疫，point_number = 4：血浆 -> js激素
                    audio_result = {
                        "hyk": 41,
                        "hynk": 42,
                        "jsk": 43,
                        "jsnk": 44,
                        "myk": 45,
                        "mynk": 46,
                        "tyk": 47,
                        "tynk": 48,
                        "xcgk": 49,
                        "xcgnk": 50,
                    }

                    if b2result is None:
                        random_audio_id = random.randint(41, 50)
                        play_audio(random_audio_id)

                    if b2result is not None:  # 化验hy、血常规xcg、体液ty、免疫my、激素js 只会出现一种可能
                        audio_id = audio_result.get(b2result)
                        if audio_id is not None:
                            play_audio(audio_id)

                        # 定义需要播放等待音频的条件映射
                        wait_conditions = {
                            "hynk": 0,  # 无条件播放
                            "xcgnk": 1,  # point_number == 1时播放
                            "tynk": 2,  # point_number == 2时播放
                            "mynk": 3,  # point_number == 3时播放
                            "jsnk": 4  # point_number == 4时播放
                        }

                        # 检查是否需要播放等待音频
                        required_point = wait_conditions.get(b2result)
                        if required_point == 0 or point_number == required_point:
                            os.system('mpg123 /home/EPRobot/mp31/z_wait.mp3')
                # elif ban2_cnt == 6:
                #    random_audio_id = random.randint(41, 50)
                #    play_audio(random_audio_id)
                #    ban2_cnt += 1

                # 答题和1234缓冲点
                # if point_number == 2 or point_number == 4:
                #    navigate_to_point(waypoints[11], turtle_vel_pub, target_status)

                # 区别就是，如果出现1或者和车上样本对应窗口不空闲，那么就要停个5s，不然(也就是不是奇数，是偶数)就直接走，反正最后总得要正常跑的
                navigate_to_point(waypoints[int(point_number) - 1], turtle_vel_pub, target_status)
                time.sleep(0.1)
                rospy.loginfo(f"Robot has taken {int(point_number) - 1} point")
                # num = (win_num - 1) * 3 + sam_num
                # play_audio((int(point_number) - 1) * 3 + sample_num)  # 既要知道到达的窗口，又要知道样本数（窗口号_样本数）
                if 1 <= point_number <= 4:
                    audio_id = (int(point_number) - 1) * 3 + sample_num  # 既要知道到达的窗口，又要知道样本数（窗口号_样本数）
                    play_audio(audio_id)

                # 该点为home点之后的准备点
                navigate_to_point(waypoints[12], turtle_vel_pub, target_status)
                time.sleep(0.5)
                send_flag_update("flag1", 1)
                rospy.loginfo("Returning homebacked ...")
            else:
                time.sleep(0.1)
    finally:
        cap.release()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
