cmake_minimum_required(VERSION 3.0.2)
project(sgbm_depth_node)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  image_transport
  cv_bridge
  message_filters
  pcl_ros
  pcl_conversions
  tf2_ros
)

find_package(OpenCV REQUIRED)
find_package(PCL REQUIRED)


catkin_package(
#  INCLUDE_DIRS include
#  LIBRARIES sgbm_depth_node
  CATKIN_DEPENDS roscpp sensor_msgs image_transport cv_bridge message_filters
  DEPENDS OpenCV
)

# 包含头文件目录
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)

add_executable(${PROJECT_NAME} src/sgbm_depth_node.cpp)

target_link_libraries(${PROJECT_NAME}
  ${catkin_LIBRARIES}
  ${OpenCV_LIBRARIES}
)