"""
High-Fidelity Simulated 4-Wheel Robot Chassis & Virtual Sensor Environment.

Simulates planar differential/skid-steer physics, left/right wheel kinematics,
and 2D LiDAR range raycasting for closed-loop testing.
"""

import math
import numpy as np
from time import perf_counter as time


class MockFourWheelChassis:
    """Simulates a 4-wheel differential-drive ground robot in a 2D obstacle world."""

    def __init__(self, x=0.0, y=0.0, yaw=0.0, track_width=0.36, wheel_radius=0.085):
        # State: position (x, y) in meters, orientation (yaw) in radians
        self.x = x
        self.y = y
        self.yaw = yaw

        # Physical parameters
        self.b = track_width
        self.r = wheel_radius

        # Current commanded velocities
        self.cmd_v = 0.0
        self.cmd_w = 0.0

        # Actual wheel velocities (m/s)
        self.v_left_front = 0.0
        self.v_left_rear = 0.0
        self.v_right_front = 0.0
        self.v_right_rear = 0.0

        # Virtual 2D obstacles: list of (x, y, radius) circles
        self.obstacles = [
            (2.0, 0.2, 0.3),    # Obstacle slightly to the right of path at 2m
            (4.0, -0.2, 0.3),   # Obstacle slightly to the left at 4m
            (6.0, 0.0, 0.4),    # Obstacle straight ahead at 6m
        ]
        self.last_update = time()

    def set_cmd_vel(self, linear_x, angular_z):
        """Updates commanded linear and angular velocity."""
        self.cmd_v = float(linear_x)
        self.cmd_w = float(angular_z)

        # In a 4-wheel skid-steer vehicle, both left wheels share v_l, both right wheels share v_r
        v_l = self.cmd_v - (self.cmd_w * self.b / 2.0)
        v_r = self.cmd_v + (self.cmd_w * self.b / 2.0)

        self.v_left_front = v_l
        self.v_left_rear = v_l
        self.v_right_front = v_r
        self.v_right_rear = v_r

    def step_physics(self, dt=None):
        """Integrates vehicle kinematics forward in time."""
        now = time()
        if dt is None:
            dt = max(1e-4, now - self.last_update)
        self.last_update = now

        # Planar unicycle kinematics from left/right wheel speeds
        v_l = (self.v_left_front + self.v_left_rear) / 2.0
        v_r = (self.v_right_front + self.v_right_rear) / 2.0

        v = (v_r + v_l) / 2.0
        w = (v_r - v_l) / self.b

        self.yaw += w * dt
        # Normalize yaw to [-pi, pi]
        self.yaw = (self.yaw + math.pi) % (2 * math.pi) - math.pi

        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt

        return {
            'x': self.x,
            'y': self.y,
            'yaw': self.yaw,
            'v': v,
            'w': w,
            'v_left_side': v_l,
            'v_right_side': v_r
        }

    def generate_laserscan(self, num_rays=360, fov_rad=math.pi, max_range=10.0):
        """Generates synthetic 2D LiDAR range scan from current robot pose."""
        angle_min = -fov_rad / 2.0
        angle_increment = fov_rad / num_rays
        ranges = []

        for i in range(num_rays):
            ray_angle = self.yaw + angle_min + i * angle_increment
            ray_dx = math.cos(ray_angle)
            ray_dy = math.sin(ray_angle)

            min_hit = max_range
            # Raycast against all obstacles
            for ox, oy, orad in self.obstacles:
                # Vector from robot to circle center
                cx = ox - self.x
                cy = oy - self.y

                dist_sq = cx * cx + cy * cy
                # If origin lies inside or on obstacle surface, clamp to range_min
                if dist_sq <= (orad * orad):
                    min_hit = 0.1
                    break

                # Projection of circle center onto ray
                proj = cx * ray_dx + cy * ray_dy
                if proj > 0:
                    perp_dist_sq = dist_sq - (proj * proj)
                    if perp_dist_sq < (orad * orad):
                        # Intersection distance
                        half_chord = math.sqrt(max(0.0, orad * orad - perp_dist_sq))
                        hit_dist = proj - half_chord
                        if hit_dist >= 0.1 and hit_dist < min_hit:
                            min_hit = hit_dist

            ranges.append(float(min_hit))

        angle_max = angle_min + max(0, num_rays - 1) * angle_increment
        return {
            'angle_min': angle_min,
            'angle_max': angle_max,
            'angle_increment': angle_increment,
            'range_min': 0.1,
            'range_max': max_range,
            'ranges': ranges
        }


def main(args=None):
    """Optional ROS 2 node entry point for mock differential chassis simulation."""
    try:
        import rclpy
        from rclpy.node import Node
        from geometry_msgs.msg import Twist
        from sensor_msgs.msg import LaserScan
        from nav_msgs.msg import Odometry
    except ImportError:
        chassis = MockFourWheelChassis()
        chassis.set_cmd_vel(0.2, 0.1)
        state = chassis.step_physics(0.1)
        print(f"[MockChassis] Standalone mode step: {state}")
        return

    class MockChassisNode(Node):
        def __init__(self):
            super().__init__('mock_chassis')
            self.chassis = MockFourWheelChassis()
            self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)
            self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
            self.cmd_sub = self.create_subscription(Twist, '/cmd_vel', self._on_cmd, 10)
            self.timer = self.create_timer(0.05, self._step)

        def _on_cmd(self, msg: Twist):
            self.chassis.set_cmd_vel(msg.linear.x, msg.angular.z)

        def _step(self):
            state = self.chassis.step_physics(0.05)
            now_msg = self.get_clock().now().to_msg()
            scan_data = self.chassis.generate_laserscan()
            scan = LaserScan()
            scan.header.stamp = now_msg
            scan.header.frame_id = 'lidar_link'
            scan.angle_min = float(scan_data['angle_min'])
            scan.angle_max = float(scan_data['angle_max'])
            scan.angle_increment = float(scan_data['angle_increment'])
            scan.range_min = float(scan_data['range_min'])
            scan.range_max = float(scan_data['range_max'])
            scan.ranges = scan_data['ranges']
            self.scan_pub.publish(scan)

            odom = Odometry()
            odom.header.stamp = now_msg
            odom.header.frame_id = 'odom'
            odom.child_frame_id = 'base_link'
            odom.pose.pose.position.x = float(state['x'])
            odom.pose.pose.position.y = float(state['y'])
            odom.pose.pose.orientation.z = math.sin(state['yaw'] / 2.0)
            odom.pose.pose.orientation.w = math.cos(state['yaw'] / 2.0)
            odom.twist.twist.linear.x = float(state['v'])
            odom.twist.twist.angular.z = float(state['w'])
            self.odom_pub.publish(odom)

    rclpy.init(args=args)
    node = MockChassisNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
