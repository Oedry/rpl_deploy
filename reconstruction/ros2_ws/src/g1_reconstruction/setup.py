from setuptools import setup, find_packages
from glob import glob
import os

from setuptools import setup, find_packages
from glob import glob
import os


package_name = 'g1_reconstruction'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='RPL',
    maintainer_email='dev@rpl.local',
    description='3D reconstruction for Unitree G1',
    license='MIT',
    entry_points={
        'console_scripts': [
            'pointcloud_node = g1_reconstruction.pointcloud_node:main',
            'rgbd_node = g1_reconstruction.rgbd_node:main',
            'fusion_node = g1_reconstruction.fusion_node:main',
            'reconstruction_node = g1_reconstruction.reconstruction_node:main',
            'lidar_projection_debug = g1_reconstruction.lidar_projection_debug:main',
            'keyframe_selector = g1_reconstruction.keyframe_selector:main',
        ],
    },
)