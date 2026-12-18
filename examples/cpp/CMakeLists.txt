cmake_minimum_required(VERSION 3.18)
project(hello-world)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Torch REQUIRED)

add_executable(hello-world main.cpp)
target_link_libraries(hello-world PRIVATE ${TORCH_LIBRARIES})
