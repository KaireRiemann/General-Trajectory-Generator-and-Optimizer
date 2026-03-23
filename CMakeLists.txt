cmake_minimum_required(VERSION 3.10)
project(NUBSplineTrajectory)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Eigen3
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)  

# Fallback for systems without proper Eigen3 CMake config
if(NOT TARGET Eigen3::Eigen)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(EIGEN3 REQUIRED eigen3)
    include_directories(${EIGEN3_INCLUDE_DIRS})
endif()

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Set build type if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin)

#test
add_executable(test src/test.cpp)
target_link_libraries(test Eigen3::Eigen  ${OpenCV_LIBS})

add_executable(test_with_minco src/test_with_minco.cpp)
target_link_libraries(test_with_minco Eigen3::Eigen  ${OpenCV_LIBS})

# add_executable(test_navigation src/test_navigation.cpp)
# target_link_libraries(test_navigation Eigen3::Eigen  ${OpenCV_LIBS})


