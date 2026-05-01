cmake_minimum_required(VERSION 4.0)
project(PF_epic1_ficture1)


set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(algebra_core INTERFACE
        include/utec/algebra/tensor_backend.h
        include/utec/algebra/shape.h
        include/utec/algebra/tensor_ops.h
        include/utec/nn/nn_ops.h)

target_include_directories(algebra_core INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen-5.0.0
)

add_executable(PF_epic1_ficture1 main.cpp)
target_link_libraries(PF_epic1_ficture1 PRIVATE algebra_core)