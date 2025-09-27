#!/usr/bin/env python3
"""
PROBLEM A: Basic Navigation
Mục tiêu: Robot di chuyển từ điểm xuất phát đến đích theo đường đi ngắn nhất
Yêu cầu: 
- Sử dụng thuật toán A* để tìm đường đi
- Bám line cơ bản
- Xử lý giao lộ đơn giản (đi thẳng)
- Không cần xử lý biển báo phức tạp
"""

import rospy
import cv2
import numpy as np
import time
import json
import math
from enum import Enum

from jetbot import Robot
from sensor_msgs.msg import LaserScan, Image
from opposite_detector import SimpleOppositeDetector
from map_navigator import MapNavigator

class RobotState(Enum):
    WAITING_FOR_LINE = 0
    DRIVING_STRAIGHT = 1
    APPROACHING_INTERSECTION = 2
    LEAVING_INTERSECTION = 3
    GOAL_REACHED = 4

class Direction(Enum):
    NORTH, EAST, SOUTH, WEST = 0, 1, 2, 3

class BasicNavigationController:
    def __init__(self):
        rospy.loginfo("Khởi tạo Basic Navigation Controller...")
        self.setup_parameters()
        self.initialize_hardware()
        
        # Khởi tạo bộ điều hướng bản đồ
        self.navigator = MapNavigator("map.json")
        self.current_node_id = self.navigator.start_node
        self.target_node_id = None
        self.planned_path = None
        self.plan_initial_route()
        
        # Khởi tạo detector giao lộ
        self.detector = SimpleOppositeDetector()
        rospy.Subscriber('/scan', LaserScan, self.detector.callback)
        rospy.Subscriber('/csi_cam_0/image_raw', Image, self.camera_callback)
        
        self.latest_image = None
        self.current_direction_index = 1  # Bắt đầu hướng EAST
        self.state_change_time = rospy.get_time()
        self._set_state(RobotState.WAITING_FOR_LINE, initial=True)
        
        rospy.loginfo("Khởi tạo hoàn tất. Sẵn sàng hoạt động.")

    def setup_parameters(self):
        """Thiết lập các tham số cơ bản"""
        self.WIDTH, self.HEIGHT = 300, 300
        self.BASE_SPEED = 0.15
        self.TURN_SPEED = 0.2
        self.TURN_DURATION_90_DEG = 0.8
        
        # ROI cho bám line
        self.ROI_Y = int(self.HEIGHT * 0.85)
        self.ROI_H = int(self.HEIGHT * 0.15)
        self.ROI_CENTER_WIDTH_PERCENT = 0.5
        
        # Tham số bám line
        self.CORRECTION_GAIN = 0.4
        self.SAFE_ZONE_PERCENT = 0.3
        self.LINE_COLOR_LOWER = np.array([0, 0, 0])
        self.LINE_COLOR_UPPER = np.array([180, 255, 75])
        self.SCAN_PIXEL_THRESHOLD = 100
        self.MAX_CORRECTION_ADJ = 0.1
        
        # Thời gian xử lý giao lộ
        self.INTERSECTION_APPROACH_DURATION = 0.5
        self.INTERSECTION_CLEARANCE_DURATION = 1.0
        
        # Mapping hướng
        self.DIRECTIONS = [Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST]
        self.LABEL_TO_DIRECTION_ENUM = {'N': Direction.NORTH, 'E': Direction.EAST, 'S': Direction.SOUTH, 'W': Direction.WEST}
        
        self.current_state = None

    def initialize_hardware(self):
        """Khởi tạo phần cứng robot"""
        try:
            self.robot = Robot()
            rospy.loginfo("Phần cứng JetBot đã được khởi tạo.")
        except Exception as e:
            rospy.logwarn(f"Không tìm thấy phần cứng JetBot, sử dụng Mock object. Lỗi: {e}")
            from unittest.mock import Mock
            self.robot = Mock()

    def plan_initial_route(self):
        """Lập kế hoạch đường đi ban đầu"""
        rospy.loginfo(f"Lập kế hoạch từ node {self.navigator.start_node} đến {self.navigator.end_node}...")
        self.planned_path = self.navigator.find_path(
            self.navigator.start_node, 
            self.navigator.end_node
        )
        if self.planned_path and len(self.planned_path) > 1:
            self.target_node_id = self.planned_path[1]
            rospy.loginfo(f"Đã tìm thấy đường đi: {self.planned_path}")
        else:
            rospy.logerr("Không tìm thấy đường đi!")

    def _set_state(self, new_state, initial=False):
        """Chuyển đổi trạng thái robot"""
        if self.current_state != new_state:
            if not initial:
                rospy.loginfo(f"Chuyển trạng thái: {self.current_state.name} -> {new_state.name}")
            self.current_state = new_state
            self.state_change_time = rospy.get_time()

    def camera_callback(self, image_msg):
        """Xử lý dữ liệu camera"""
        try:
            if image_msg.encoding.endswith('compressed'):
                np_arr = np.frombuffer(image_msg.data, np.uint8)
                cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            else:
                cv_image = np.frombuffer(image_msg.data, dtype=np.uint8).reshape(
                    image_msg.height, image_msg.width, -1)
            if 'rgb' in image_msg.encoding:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
            self.latest_image = cv2.resize(cv_image, (self.WIDTH, self.HEIGHT))
        except Exception as e:
            rospy.logerr(f"Lỗi chuyển đổi ảnh: {e}")

    def _get_line_center(self, image, roi_y, roi_h):
        """Tìm trung tâm vạch kẻ đường trong ROI"""
        if image is None:
            return None
        
        roi = image[roi_y : roi_y + roi_h, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Tạo mặt nạ màu sắc
        color_mask = cv2.inRange(hsv, self.LINE_COLOR_LOWER, self.LINE_COLOR_UPPER)
        
        # Tạo mặt nạ tập trung ở giữa
        focus_mask = np.zeros_like(color_mask)
        roi_height, roi_width = focus_mask.shape
        center_width = int(roi_width * self.ROI_CENTER_WIDTH_PERCENT)
        start_x = (roi_width - center_width) // 2
        end_x = start_x + center_width
        cv2.rectangle(focus_mask, (start_x, 0), (end_x, roi_height), 255, -1)
        
        # Kết hợp hai mặt nạ
        final_mask = cv2.bitwise_and(color_mask, focus_mask)
        
        # Tìm contours
        _, contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
            
        c = max(contours, key=cv2.contourArea)
        
        if cv2.contourArea(c) < self.SCAN_PIXEL_THRESHOLD:
            return None

        M = cv2.moments(c)
        if M["m00"] > 0:
            return int(M["m10"] / M["m00"])
        return None

    def correct_course(self, line_center_x):
        """Điều chỉnh hướng đi để bám line"""
        error = line_center_x - (self.WIDTH / 2)
        
        # Đi thẳng nếu sai số nhỏ
        if abs(error) < (self.WIDTH / 2) * self.SAFE_ZONE_PERCENT:
            self.robot.set_motors(self.BASE_SPEED, self.BASE_SPEED)
            return

        # Tính toán lực điều chỉnh
        adj = (error / (self.WIDTH / 2)) * self.CORRECTION_GAIN
        adj = np.clip(adj, -self.MAX_CORRECTION_ADJ, self.MAX_CORRECTION_ADJ)
        
        # Áp dụng điều chỉnh
        left_motor = self.BASE_SPEED + adj
        right_motor = self.BASE_SPEED - adj
        self.robot.set_motors(left_motor, right_motor)

    def turn_robot(self, degrees, update_main_direction=True):
        """Quay robot một góc nhất định"""
        duration = abs(degrees) / 90.0 * self.TURN_DURATION_90_DEG
        
        if degrees > 0:
            self.robot.set_motors(self.TURN_SPEED, -self.TURN_SPEED)
        elif degrees < 0:
            self.robot.set_motors(-self.TURN_SPEED, self.TURN_SPEED)
        
        if degrees != 0:
            start_time = rospy.get_time()
            while rospy.get_time() - start_time < duration:
                rospy.sleep(0.01)

        self.robot.stop()
        
        if update_main_direction and degrees % 90 == 0 and degrees != 0:
            num_turns = round(degrees / 90)
            self.current_direction_index = (self.current_direction_index + num_turns + 4) % 4
            rospy.loginfo(f"Hướng đi mới: {self.DIRECTIONS[self.current_direction_index].name}")
        
        time.sleep(0.5)

    def map_absolute_to_relative(self, target_direction_label, current_robot_direction):
        """Chuyển đổi hướng tuyệt đối thành hành động tương đối"""
        target_dir = self.LABEL_TO_DIRECTION_ENUM.get(target_direction_label)
        if target_dir is None:
            return None

        current_idx = current_robot_direction.value
        target_idx = target_dir.value
        
        diff = (target_idx - current_idx + 4) % 4 
        
        if diff == 0:
            return 'straight'
        elif diff == 1:
            return 'right'
        elif diff == 3: 
            return 'left'
        else: 
            return 'turn_around'

    def handle_intersection(self):
        """Xử lý giao lộ - đi thẳng theo kế hoạch"""
        rospy.loginfo("Xử lý giao lộ...")
        self.robot.stop()
        time.sleep(0.5)

        current_direction = self.DIRECTIONS[self.current_direction_index]
        
        # Lấy hướng đi tiếp theo từ kế hoạch
        planned_direction_label = self.navigator.get_next_direction_label(
            self.current_node_id, self.planned_path)
        
        if not planned_direction_label:
            rospy.logerr("Không tìm thấy hướng đi tiếp theo!")
            return

        planned_action = self.map_absolute_to_relative(planned_direction_label, current_direction)
        rospy.loginfo(f"Kế hoạch: Đi {planned_action} (hướng {planned_direction_label})")

        # Thực hiện hành động
        if planned_action == 'straight':
            rospy.loginfo("Đi thẳng")
        elif planned_action == 'right':
            rospy.loginfo("Rẽ phải")
            self.turn_robot(90, True)
        elif planned_action == 'left':
            rospy.loginfo("Rẽ trái")
            self.turn_robot(-90, True)
        else:
            rospy.logwarn("Không thể thực hiện hành động này")
            return

        # Cập nhật vị trí
        current_index = self.planned_path.index(self.current_node_id)
        if current_index + 1 < len(self.planned_path):
            self.current_node_id = self.planned_path[current_index + 1]
            if current_index + 2 < len(self.planned_path):
                self.target_node_id = self.planned_path[current_index + 2]
            else:
                self.target_node_id = self.navigator.end_node

        rospy.loginfo(f"Đã đến node {self.current_node_id}")

    def run(self):
        """Vòng lặp chính của robot"""
        rospy.loginfo("Bắt đầu vòng lặp chính...")
        time.sleep(3)
        rospy.loginfo("Hành trình bắt đầu!")
        
        self.detector.start_scanning()
        rate = rospy.Rate(20)
        
        while not rospy.is_shutdown():
            # Trạng thái chờ tìm line
            if self.current_state == RobotState.WAITING_FOR_LINE:
                rospy.loginfo_throttle(5, "Đang tìm vạch kẻ đường...")
                self.robot.stop()

                if self.latest_image is None:
                    rate.sleep()
                    continue
                
                line_center = self._get_line_center(self.latest_image, self.ROI_Y, self.ROI_H)
                if line_center is not None:
                    rospy.loginfo("Đã tìm thấy vạch kẻ đường!")
                    self._set_state(RobotState.DRIVING_STRAIGHT)

            # Trạng thái bám line
            elif self.current_state == RobotState.DRIVING_STRAIGHT:
                if self.latest_image is None:
                    self.robot.stop()
                    rate.sleep()
                    continue

                # Kiểm tra giao lộ bằng LiDAR
                if self.detector.process_detection():
                    rospy.loginfo("Phát hiện giao lộ!")
                    self.robot.stop()
                    time.sleep(0.5)
                    
                    if self.current_node_id == self.navigator.end_node:
                        rospy.loginfo("ĐÃ ĐẾN ĐÍCH!")
                        self._set_state(RobotState.GOAL_REACHED)
                    else:
                        self._set_state(RobotState.APPROACHING_INTERSECTION)
                    continue

                # Bám line bình thường
                line_center = self._get_line_center(self.latest_image, self.ROI_Y, self.ROI_H)
                if line_center is not None:
                    self.correct_course(line_center)
                else:
                    rospy.logwarn("Mất vạch kẻ đường!")
                    self.robot.stop()

            # Trạng thái tiến vào giao lộ
            elif self.current_state == RobotState.APPROACHING_INTERSECTION:
                self.robot.set_motors(self.BASE_SPEED, self.BASE_SPEED)
                
                if rospy.get_time() - self.state_change_time > self.INTERSECTION_APPROACH_DURATION:
                    rospy.loginfo("Đã vào giao lộ, xử lý...")
                    self.robot.stop()
                    time.sleep(0.5)
                    
                    if self.current_node_id == self.navigator.end_node:
                        rospy.loginfo("ĐÃ ĐẾN ĐÍCH!")
                        self._set_state(RobotState.GOAL_REACHED)
                    else:
                        self.handle_intersection()
                        self._set_state(RobotState.LEAVING_INTERSECTION)

            # Trạng thái rời giao lộ
            elif self.current_state == RobotState.LEAVING_INTERSECTION:
                self.robot.set_motors(self.BASE_SPEED, self.BASE_SPEED)
                
                if rospy.get_time() - self.state_change_time > self.INTERSECTION_CLEARANCE_DURATION:
                    rospy.loginfo("Đã rời giao lộ, tiếp tục bám line")
                    self._set_state(RobotState.DRIVING_STRAIGHT)

            # Trạng thái hoàn thành
            elif self.current_state == RobotState.GOAL_REACHED:
                rospy.loginfo("HOÀN THÀNH NHIỆM VỤ!")
                self.robot.stop()
                break

            rate.sleep()

        self.cleanup()

    def cleanup(self):
        """Dọn dẹp tài nguyên"""
        rospy.loginfo("Dừng robot và giải phóng tài nguyên...")
        if hasattr(self, 'robot') and self.robot is not None:
            self.robot.stop()
        
        if hasattr(self, 'detector') and self.detector is not None:
            self.detector.stop_scanning()
            
        rospy.loginfo("Đã giải phóng tài nguyên.")

def main():
    rospy.init_node('basic_navigation_node', anonymous=True)
    try:
        controller = BasicNavigationController()
        controller.run()
    except rospy.ROSInterruptException:
        rospy.loginfo("Node đã bị ngắt.")
    except Exception as e:
        rospy.logerr(f"Lỗi không xác định: {e}", exc_info=True)

if __name__ == '__main__':
    main()
