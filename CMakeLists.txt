# Clean build script

cmake_minimum_required(VERSION 3.12)
project(VectorSearchEngine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(db_engine src/server.cpp)

# Enable compiler optimizations for distance matrix iterations
target_compile_options(db_engine PRIVATE -O3 -pthread)

# Windows MinGW needs WinSock and _WIN32_WINNT for httplib CreateFile2
if(WIN32)
    target_compile_definitions(db_engine PRIVATE _WIN32_WINNT=0x0A00)
    target_link_libraries(db_engine ws2_32 wsock32)
endif()