import rospy
import yaml
import time
from geometry_msgs.msg import PoseStamped
from move_base_msgs.msg import MoveBaseActionFeedback
import os
import math
from PIL import Image
import ban11_2
import ban22
import random


# 加载发点的文件获取点的全部信息
def load_waypoints(filename):
    with open(filename, 'r') as file:
        waypoints = yaml.safe_load(file)
    return waypoints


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
    rospy.init_node('pubpose')
    target_status = TargetStatus()
    rospy.Subscriber('/move_base/feedback', MoveBaseActionFeedback, feedback_callback, target_status)
    turtle_vel_pub = rospy.Publisher('move_base_simple/goal', PoseStamped, queue_size=1)
    rospy.sleep(0.5)
    waypoints = load_waypoints("waypoints.yaml")
    rospy.loginfo("Loaded {} waypoints.".format(len(waypoints)))

    # 此时车在原点
    navigate_to_point(waypoints[13], turtle_vel_pub, target_status)  # 修改home点靠近识别板一点（第一次识别车头不会歪）
    time.sleep(1)
    rospy.loginfo("Arrive at the identification board one")

    cnt = 3
    b1result = {}

    # 开始识别
    while True:
        if cnt == 3:
            detect = ban11.Recognizer()
            b1result = detect.detect_code()
            for _ in range(2):
                new_results = detect.detect_code(timeout=2)
                b1result.update(new_results)

            while b1result == {}:
                b1result = detect.detect_code()
                for _ in range(2):
                    new_results = detect.detect_code(timeout=2)
                    b1result.update(new_results)
            # 每次进入识别，只要只识别出一个，下一圈还要进行识别
            if len(b1result) == 1:
                cnt = 4
            elif len(b1result) == 2:
                cnt = 2

        if b1result:  # b1result为字典 {窗口号:取药字母}
            priority_order = ['ABC', 'BC', 'AC', 'AB', 'C', 'B',
                              'A']  # priority_order = ['ABC', 'AB', 'AC', 'BC', 'A', 'B', 'C']  改priority_order也需要改region_list, 单个没影响
            # point_number表示的是窗口号(1 2 3 4)，不是点位，也就是这里既得到的是要配送的窗口号，同时也知道要拿的是什么样本
            point_type = ''
            point_number = 0

            for p_type in priority_order:
                for region, content in b1result.items():
                    if content == p_type:
                        point_type = content
                        point_number = region
                        break
                if point_type:
                    break

        region_list = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']  # region_list = ['A', 'B', 'C', 'AB', 'BC', 'AC', 'ABC']
        if point_type in region_list:
            # 配置导航顺序、目标点索引和音频编号的映射关系
            order_map = {
                # A-0,B-1,C-2
                'A': [('A', 4, 0)],
                'B': [('B', 5, 1)],
                'C': [('C', 6, 2)],
                'AB': [('B', 5, 1), ('A', 4, 0)],  # 先走C,再走A,再走B
                'BC': [('C', 6, 2), ('B', 5, 1)],
                'AC': [('C', 6, 2), ('A', 4, 0)],
                'ABC': [('C', 6, 2), ('A', 4, 0), ('B', 5, 1)]  # CAB改成了CBA
            }

            navigate_to_point(waypoints[7], turtle_vel_pub, target_status)  # 先到缓冲点
            time.sleep(1)
            rospy.loginfo("Navigating to waypoint {}".format(point_type))

            # 注意这里是个循环，先执行循环的是离起点更近的点（地图上看是CAB），这样不用回头走。比如是ABC，那么循环就要执行三次，也就是走了三个点，播了三次语音
            sample_num = 0  # 记录取了多少样本
            for point_info in order_map[point_type]:
                point_name, waypoint_idx, audio_idx = point_info
                navigate_to_point(waypoints[waypoint_idx], turtle_vel_pub, target_status)
                time.sleep(3)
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
                time.sleep(1)

            # 执行完后发到ABC区域与识别板2之间的缓冲点
            navigate_to_point(waypoints[10], turtle_vel_pub, target_status)  # ABC区域与识别板2之间的缓冲点
            time.sleep(1)

            # 发到识别板2的部分开始识别板2的处理
            navigate_to_point(waypoints[9], turtle_vel_pub, target_status)  # Navigate to 9th waypoint
            time.sleep(1)
            rospy.loginfo("Arrived AnswerPoint Successfully")

            b2result = ban22.detect()  # 首次检测
            if not b2result:
                random_audio_id = random.randint(41, 50)  # 41-50之间的随机数
                play_audio(random_audio_id)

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

            if b2result:  # 化验hy、血常规xcg、体液ty、免疫my、激素js 只会出现一种可能
                audio_id = audio_result.get(b2result)
                if audio_id is not None:
                    play_audio(audio_id)
                if b2result == "hynk":
                    time.sleep(3)
                elif b2result == "xcgnk" and point_number == 1:
                    time.sleep(3)
                elif b2result == "tynk" and point_number == 2:
                    time.sleep(3)
                elif b2result == "mynk" and point_number == 3:
                    time.sleep(3)
                elif b2result == "jsnk" and point_number == 4:
                    time.sleep(3)

            # 发到下一个缓冲点也就是识别板2 与 1234区域的缓冲点
            navigate_to_point(waypoints[11], turtle_vel_pub, target_status)
            time.sleep(1)

            # 区别就是，如果出现1或者和车上样本对应窗口不空闲，那么就要停个5s，不然(也就是不是奇数，是偶数)就直接走，反正最后总得要正常跑的
            navigate_to_point(waypoints[int(point_number) - 1], turtle_vel_pub, target_status)
            time.sleep(1)
            rospy.loginfo(f"Robot has taken {int(point_number) - 1} point")
            # num = (win_num - 1) * 3 + sam_num
            if 1 <= point_number <= 4:
                audio_id = (int(point_number) - 1) * 3 + sample_num  # 既要知道到达的窗口，又要知道样本数（窗口号_样本数）
                play_audio(audio_id)

        if point_number in b1result:
            del b1result[point_number]
        cnt -= 1

        if cnt == 0:
            cnt = 3
        # 返回起点
        navigate_to_point(waypoints[12], turtle_vel_pub, target_status)
        time.sleep(1)
        navigate_to_point(waypoints[13], turtle_vel_pub, target_status)
        rospy.loginfo("Return home successfully")
        time.sleep(1)


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
