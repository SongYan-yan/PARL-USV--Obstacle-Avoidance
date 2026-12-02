#!/usr/bin/env python3
"""Adapt FAST-LIO odometry to the pose and body velocity planner inputs."""

import math

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_to_yaw(quaternion):
    siny_cosp = 2.0 * (
        quaternion.w * quaternion.z + quaternion.x * quaternion.y
    )
    cosy_cosp = 1.0 - 2.0 * (
        quaternion.y * quaternion.y + quaternion.z * quaternion.z
    )
    return math.atan2(siny_cosp, cosy_cosp)


class FastlioOdometryAdapter:
    def __init__(self):
        rospy.init_node("fastlio_odometry_adapter")
        self.odom_topic = str(rospy.get_param("~odom_topic", "/Odometry"))
        self.pose_topic = str(
            rospy.get_param("~pose_topic", "/usv/localization/pose")
        )
        self.velocity_topic = str(
            rospy.get_param(
                "~velocity_topic", "/usv/localization/velocity_body"
            )
        )
        self.output_frame = str(rospy.get_param("~output_frame", "map"))
        self.filter_alpha = float(
            np.clip(rospy.get_param("~velocity_filter_alpha", 0.45), 0.0, 1.0)
        )
        self.max_derivative_dt = max(
            0.1, float(rospy.get_param("~max_derivative_dt", 0.5))
        )

        self.previous_stamp = None
        self.previous_xy = None
        self.previous_yaw = None
        self.filtered_velocity = np.zeros(3, dtype=float)

        self.pose_pub = rospy.Publisher(
            self.pose_topic, PoseStamped, queue_size=10
        )
        self.velocity_pub = rospy.Publisher(
            self.velocity_topic, TwistStamped, queue_size=10
        )
        rospy.Subscriber(
            self.odom_topic, Odometry, self._odometry_callback, queue_size=20
        )
        rospy.loginfo(
            "FAST-LIO localization adapter: %s -> %s, %s (frame=%s)",
            self.odom_topic,
            self.pose_topic,
            self.velocity_topic,
            self.output_frame,
        )

    def _odometry_callback(self, message):
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        values = np.array([
            position.x,
            position.y,
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        ], dtype=float)
        quaternion_norm = float(np.linalg.norm(values[2:]))
        if not np.all(np.isfinite(values)) or quaternion_norm < 0.5:
            rospy.logwarn_throttle(2.0, "Rejected invalid FAST-LIO odometry")
            return

        stamp = message.header.stamp
        if stamp == rospy.Time(0):
            stamp = rospy.Time.now()
        yaw = quaternion_to_yaw(orientation)
        xy = np.array([position.x, position.y], dtype=float)

        if self.previous_stamp is not None:
            dt = (stamp - self.previous_stamp).to_sec()
            if dt <= 0.0:
                rospy.logwarn_throttle(
                    2.0, "Rejected non-increasing FAST-LIO timestamp"
                )
                return
            if dt <= self.max_derivative_dt:
                world_velocity = (xy - self.previous_xy) / dt
                c_yaw = math.cos(yaw)
                s_yaw = math.sin(yaw)
                measured = np.array([
                    c_yaw * world_velocity[0] + s_yaw * world_velocity[1],
                    -s_yaw * world_velocity[0] + c_yaw * world_velocity[1],
                    wrap_angle(yaw - self.previous_yaw) / dt,
                ], dtype=float)
                self.filtered_velocity += self.filter_alpha * (
                    measured - self.filtered_velocity
                )
            else:
                self.filtered_velocity[:] = 0.0
                rospy.logwarn_throttle(
                    2.0, "FAST-LIO odometry gap %.3f s; velocity reset", dt
                )

        self.previous_stamp = stamp
        self.previous_xy = xy
        self.previous_yaw = yaw

        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = self.output_frame
        pose.pose = message.pose.pose
        self.pose_pub.publish(pose)

        velocity = TwistStamped()
        velocity.header.stamp = stamp
        velocity.header.frame_id = "base_link"
        velocity.twist.linear.x = float(self.filtered_velocity[0])
        velocity.twist.linear.y = float(self.filtered_velocity[1])
        velocity.twist.angular.z = float(self.filtered_velocity[2])
        self.velocity_pub.publish(velocity)


if __name__ == "__main__":
    try:
        FastlioOdometryAdapter()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
