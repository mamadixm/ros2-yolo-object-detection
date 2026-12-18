"""ROS 2 node publishing webcam, video file, or static image frames as sensor_msgs/Image."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
from cv_bridge import CvBridge, CvBridgeError
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class VideoSourceNode(Node):
    """Publishes frames from a webcam, looping video file, or static image."""

    def __init__(self) -> None:
        super().__init__("video_source_node")

        self.declare_parameter("source", "0")
        self.declare_parameter("fps", 15.0)
        self.declare_parameter("frame_id", "camera_link")
        self.declare_parameter("topic", "/camera/image_raw")

        self._source = str(self.get_parameter("source").value).strip()
        self._fps = float(self.get_parameter("fps").value)
        self._frame_id = str(self.get_parameter("frame_id").value)
        self._topic = str(self.get_parameter("topic").value)

        if self._fps <= 0.0:
            self.get_logger().error(f"Invalid fps={self._fps}; must be > 0.")
            raise ValueError(f"fps must be > 0, got {self._fps}")

        self._bridge = CvBridge()
        self._capture: Optional[cv2.VideoCapture] = None
        self._static_frame: Optional[np.ndarray] = None
        self._is_video_file = False

        self._init_source()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self._pub = self.create_publisher(Image, self._topic, qos)
        self._timer = self.create_timer(1.0 / self._fps, self._timer_callback)

        self.get_logger().info(
            f"VideoSourceNode started | source={self._source}, fps={self._fps}, "
            f"frame_id={self._frame_id}, topic={self._topic}"
        )

    def _init_source(self) -> None:
        """Open webcam, video file, or load static image."""
        if self._source.isdigit():
            cam_index = int(self._source)
            cap = cv2.VideoCapture(cam_index)
            if not cap.isOpened():
                cap.release()
                self.get_logger().error(f"Failed to open webcam index {cam_index}.")
                raise RuntimeError(f"Cannot open webcam index {cam_index}")
            self._capture = cap
            return

        source_path = Path(self._source)
        if source_path.suffix.lower() in _IMAGE_EXTENSIONS:
            frame = cv2.imread(str(source_path))
            if frame is None:
                self.get_logger().error(f"Failed to read static image '{source_path}'.")
                raise RuntimeError(f"Cannot read static image '{source_path}'")
            self._static_frame = frame
            return

        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            cap.release()
            self.get_logger().error(f"Failed to open video file '{source_path}'.")
            raise RuntimeError(f"Cannot open video file '{source_path}'")
        self._capture = cap
        self._is_video_file = True

    def _read_next_frame(self) -> Optional[np.ndarray]:
        """Retrieve next BGR frame, looping video files cleanly at EOF."""
        if self._static_frame is not None:
            return self._static_frame

        if self._capture is None:
            return None

        ok, frame = self._capture.read()
        if ok and frame is not None:
            return frame

        if self._is_video_file:
            # Rewind to frame 0; reopen if backend does not support seeking
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._capture.read()
            if ok and frame is not None:
                return frame

            self._capture.release()
            self._capture = cv2.VideoCapture(self._source)
            if self._capture.isOpened():
                ok, frame = self._capture.read()
                if ok and frame is not None:
                    return frame

        self.get_logger().warning(f"Failed to read frame from source '{self._source}'.")
        return None

    def _timer_callback(self) -> None:
        """Publish the next frame on schedule."""
        frame = self._read_next_frame()
        if frame is None:
            return

        try:
            msg = self._bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self._frame_id
            self._pub.publish(msg)
        except (CvBridgeError, Exception) as exc:
            self.get_logger().error(f"Failed to publish frame: {exc}")

    def destroy_node(self) -> bool:
        """Release video capture resources before node shutdown."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    """Entry point for video_source_node."""
    rclpy.init(args=args)
    node: VideoSourceNode | None = None
    try:
        node = VideoSourceNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
