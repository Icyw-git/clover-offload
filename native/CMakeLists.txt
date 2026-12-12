cmake_minimum_required(VERSION 3.16)
project(clover_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_executable(runtime_test runtime_test.cpp)
target_link_libraries(runtime_test PRIVATE Threads::Threads)

if(MSVC)
    target_compile_options(runtime_test PRIVATE /W4 /WX)
else()
    target_compile_options(runtime_test PRIVATE -Wall -Wextra -Werror)
endif()

include(CTest)
enable_testing()
add_test(NAME runtime_test COMMAND runtime_test)
