"""ROS 2 adapter: ArUco PoseStamped in, Twist velocity command out."""

from __future__ import annotations

import math
import time

from .pid import ArucoFollower, MarkerObservation


def marker_yaw_from_quaternion(q) -> float:
    norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if norm == 0.0:
        return 0.0
    x, y, z, w = q.x / norm, q.y / norm, q.z / norm, q.w / norm
    normal_x = 2.0 * (x * z + y * w)
    normal_z = 1.0 - 2.0 * (x * x + y * y)
    return math.atan2(normal_x, -normal_z)


def marker_from_pose(msg) -> MarkerObservation:
    return MarkerObservation(
        lateral_m=float(msg.pose.position.x),
        forward_m=float(msg.pose.position.z),
        yaw_rad=marker_yaw_from_quaternion(msg.pose.orientation),
        stamp_s=time.monotonic(),
    )


def run(
    *,
    pose_topic: str = "/aruco_pose",
    cmd_vel_topic: str = "/cmd_vel",
    control_hz: float = 10.0,
    moving: bool = True,
) -> None:
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from rclpy.node import Node

    class Go2FollowerNode(Node):
        def __init__(self) -> None:
            super().__init__("unitree_go2_aruco_follower")
            self.marker: MarkerObservation | None = None
            self.follower = ArucoFollower(moving=moving)
            self.last_time = time.monotonic()
            self.create_subscription(PoseStamped, pose_topic, self._on_pose, 10)
            self.publisher = self.create_publisher(Twist, cmd_vel_topic, 10)
            self.create_timer(1.0 / control_hz, self._control)

        def _on_pose(self, msg) -> None:
            self.marker = marker_from_pose(msg)

        def _control(self) -> None:
            now = time.monotonic()
            dt = now - self.last_time
            self.last_time = now
            command = self.follower.update(self.marker, dt, now_s=now)
            if command is None:
                return
            msg = Twist()
            msg.linear.x, msg.linear.y, msg.angular.z = command
            self.publisher.publish(msg)

    rclpy.init()
    node = Go2FollowerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    run()
