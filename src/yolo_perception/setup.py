from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'yolo_perception'

config_files = glob('config/*.yaml')
launch_files = glob('launch/*.launch.py')

data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
]

if config_files:
    data_files.append((os.path.join('share', package_name, 'config'), config_files))

if launch_files:
    data_files.append((os.path.join('share', package_name, 'launch'), launch_files))

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Maintainer',
    maintainer_email='maintainer@example.com',
    description='Production-ready ROS 2 YOLO object detection perception package.',
    license='MIT',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'yolo_node = yolo_perception.yolo_node:main',
            'video_source_node = yolo_perception.video_source_node:main',
        ],
    },
)
