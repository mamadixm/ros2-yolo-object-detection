"""ROS 2 node wrapping YoloDetector for real-time object detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge, CvBridgeError
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
import yaml

from yolo_perception.detector import DetectionResult, YoloDetector


class YoloPerceptionNode(Node):
    """ROS 2 perception node publishing Detection2DArray and optional debug images."""

    def __init__(self) -> None:
        super().__init__("yolo_node")

        # Declare config/model override parameters first
        self.declare_parameter("config_path", "")
        self.declare_parameter("model_path", "")

        config_path_param = str(self.get_parameter("config_path").value).strip()
        if config_path_param:
            resolved_config_path = Path(config_path_param)
        else:
            share_dir = Path(get_package_share_directory("yolo_perception"))
            resolved_config_path = share_dir / "config" / "params.yaml"

        config = self._load_yaml(resolved_config_path)

        model_path_param = str(self.get_parameter("model_path").value).strip()
        if model_path_param:
            config.setdefault("model", {})["path"] = model_path_param

        # Declare ROS topic/debug parameters using YAML values as defaults
        ros_cfg = config.get("ros", {})
        self.declare_parameter("input_topic", str(ros_cfg.get("input_topic", "/camera/image_raw")))
        self.declare_parameter(
            "detections_topic", str(ros_cfg.get("detections_topic", "/perception/detections"))
        )
        self.declare_parameter(
            "debug_topic", str(ros_cfg.get("debug_topic", "/perception/debug_image"))
        )
        self.declare_parameter(
            "publish_debug_image", bool(ros_cfg.get("publish_debug_image", True))
        )

        self._input_topic = str(self.get_parameter("input_topic").value)
        self._detections_topic = str(self.get_parameter("detections_topic").value)
        self._debug_topic = str(self.get_parameter("debug_topic").value)
        self._publish_debug_image = bool(self.get_parameter("publish_debug_image").value)

        self._bridge = CvBridge()
        self._detector = YoloDetector(config=config, warmup=True)

        # Best-effort depth=1 connects to both BEST_EFFORT and RELIABLE cameras without backlog
        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self._detections_pub = self.create_publisher(
            Detection2DArray, self._detections_topic, reliable_qos
        )
        self._debug_pub = self.create_publisher(Image, self._debug_topic, reliable_qos)
        self._image_sub = self.create_subscription(
            Image, self._input_topic, self._image_callback, image_qos
        )

        self.get_logger().info(
            "YoloPerceptionNode started | "
            f"model={self._detector.model_path}, "
            f"device={self._detector.device} (half={self._detector.half}), "
            f"in={self._input_topic}, "
            f"out={self._detections_topic}, "
            f"debug={self._debug_topic} (enabled={self._publish_debug_image}), "
            f"roi={self._detector.roi_enabled}, "
            f"debounce={self._detector.debouncer.enabled}"
            f"({self._detector.debouncer.min_hits}/{self._detector.debouncer.window_size})"
        )

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        """Load YAML configuration file into a dictionary."""
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping at root of YAML config: {path}")
        return data

    def _build_detection_array(
        self, msg: Image, results: list[DetectionResult]
    ) -> Detection2DArray:
        """Convert DetectionResult list into a vision_msgs/Detection2DArray."""
        array_msg = Detection2DArray()
        array_msg.header = msg.header

        for res in results:
            det = Detection2D()
            det.header = msg.header

            x, y, w, h = res.bbox
            det.bbox.center.position.x = float(x) + (float(w) * 0.5)
            det.bbox.center.position.y = float(y) + (float(h) * 0.5)
            det.bbox.size_x = float(w)
            det.bbox.size_y = float(h)

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = res.label
            hyp.hypothesis.score = float(res.confidence)
            det.results.append(hyp)

            array_msg.detections.append(det)

        return array_msg

    def _image_callback(self, msg: Image) -> None:
        """Process incoming camera frame and publish detections and optional debug image."""
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except (CvBridgeError, Exception) as exc:
            self.get_logger().error(f"Failed to convert incoming image: {exc}")
            return

        draw_debug = self._publish_debug_image and (self._debug_pub.get_subscription_count() > 0)

        try:
            detections, debug_frame, _ = self._detector.process(frame, draw_debug=draw_debug)
        except Exception as exc:
            self.get_logger().error(f"Detector inference failed: {exc}")
            return

        # Always publish Detection2DArray (including empty) so downstream clears stale targets
        self._detections_pub.publish(self._build_detection_array(msg, detections))

        if draw_debug and debug_frame is not None:
            try:
                debug_msg = self._bridge.cv2_to_imgmsg(debug_frame, encoding="bgr8")
                debug_msg.header = msg.header
                self._debug_pub.publish(debug_msg)
            except (CvBridgeError, Exception) as exc:
                self.get_logger().error(f"Failed to publish debug image: {exc}")


def main(args: list[str] | None = None) -> None:
    """Entry point for yolo_node."""
    rclpy.init(args=args)
    node: YoloPerceptionNode | None = None
    try:
        node = YoloPerceptionNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
