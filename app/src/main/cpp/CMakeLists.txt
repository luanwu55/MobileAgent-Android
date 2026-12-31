
cmake_minimum_required(VERSION 3.22.1)
project(vlmjni)

# llama.cpp build options
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)

# Shared libraries with statically registered CPU backend
set(BUILD_SHARED_LIBS       ON  CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL         OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS   OFF CACHE BOOL "" FORCE)
set(GGML_CPU               ON  CACHE BOOL "" FORCE)

# Disable OpenCL for the initial CPU baseline
set(GGML_OPENCL                  OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL_USE_ADRENO_KERNELS OFF CACHE BOOL "" FORCE)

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

# Dynamic backend modules must be placed in Android jniLibs.
set(GGML_ANDROID_BACKEND_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}"
)
file(MAKE_DIRECTORY "${GGML_ANDROID_BACKEND_DIR}")

# Remove only stale generated ggml backend modules.
file(GLOB GGML_OLD_BACKEND_MODULES
    "${GGML_ANDROID_BACKEND_DIR}/libggml-cpu-*.so"
    "${GGML_ANDROID_BACKEND_DIR}/libggml-opencl*.so"
)
if(GGML_OLD_BACKEND_MODULES)
    file(REMOVE ${GGML_OLD_BACKEND_MODULES})
endif()

# ggml_add_backend_library uses CMAKE_RUNTIME_OUTPUT_DIRECTORY
# as the output directory for MODULE backends.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${GGML_ANDROID_BACKEND_DIR}")

# Build llama.cpp
add_subdirectory(llama.cpp)

# Apply Android module output naming and directory to every backend.
foreach(backend IN LISTS GGML_AVAILABLE_BACKENDS)
    if(TARGET "${backend}")
        set_target_properties("${backend}" PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${GGML_ANDROID_BACKEND_DIR}"
            VERSION ""
            SOVERSION ""
        )
    endif()
endforeach()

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
