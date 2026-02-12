cmake_minimum_required(VERSION 3.18)
project(perceptron LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(perceptron src/perceptron.cpp)

# Ensure the extension is installed into the wheel
install(TARGETS perceptron
  LIBRARY DESTINATION .
  RUNTIME DESTINATION .
)
