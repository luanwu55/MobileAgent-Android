cmake_minimum_required(VERSION 3.22.1)
project(vlmjni)

# llama.cpp build options
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS    ON  CACHE BOOL "" FORCE)
set(GGML_OPENMP          OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE       OFF CACHE BOOL "" FORCE)

# Optimized native build
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    add_compile_options(-O3 -DNDEBUG)
endif()

# Android 15+ 16 KB page alignment
add_link_options(
    "-Wl,-z,max-page-size=16384"
    "-Wl,-z,common-page-size=16384"
)

# Build llama.cpp
add_subdirectory(llama.cpp)

# JNI library
add_library(vlmjni SHARED vlm_jni.cpp)

target_include_directories(vlmjni PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/tools/mtmd
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/common
)

find_library(log-lib log)

# Link multimodal, llama and chat-template libraries
target_link_libraries(vlmjni PRIVATE
    mtmd
    llama
    llama-common
    ${log-lib}
)
