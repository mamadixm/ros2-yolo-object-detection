"""Launch file for yolo_perception with optional video source node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """Generate launch description for yolo_node and optional video_source_node."""
    declare_use_video_source = DeclareLaunchArgument(
        "use_video_source",
        default_value="false",
        description="Launch video_source_node when true.",
    )
    declare_source = DeclareLaunchArgument(
        "source",
        default_value="0",
        description="Camera index, video file path, or image file path.",
    )
    declare_fps = DeclareLaunchArgument(
        "fps",
        default_value="15.0",
        description="Publishing rate (Hz) for video_source_node.",
    )
    declare_debug = DeclareLaunchArgument(
        "debug",
        default_value="true",
        description="Enable annotated debug image publishing in yolo_node.",
    )
    declare_model_path = DeclareLaunchArgument(
        "model_path",
        default_value="",
        description="Optional override for model.path in params.yaml.",
    )
    declare_config_path = DeclareLaunchArgument(
        "config_path",
        default_value="",
        description="Optional path to custom YAML config file.",
    )

    yolo_node = Node(
        package="yolo_perception",
        executable="yolo_node",
        name="yolo_node",
        output="screen",
        parameters=[
            {
                "config_path": ParameterValue(LaunchConfiguration("config_path"), value_type=str),
                "model_path": ParameterValue(LaunchConfiguration("model_path"), value_type=str),
                "publish_debug_image": ParameterValue(
                    LaunchConfiguration("debug"), value_type=bool
                ),
            }
        ],
    )

    video_source_node = Node(
        package="yolo_perception",
        executable="video_source_node",
        name="video_source_node",
        output="screen",
        condition=IfCondition(LaunchConfiguration("use_video_source")),
        parameters=[
            {
                "source": ParameterValue(LaunchConfiguration("source"), value_type=str),
                "fps": ParameterValue(LaunchConfiguration("fps"), value_type=float),
            }
        ],
    )

    return LaunchDescription(
        [
            declare_use_video_source,
            declare_source,
            declare_fps,
            declare_debug,
            declare_model_path,
            declare_config_path,
            yolo_node,
            video_source_node,
        ]
    )
