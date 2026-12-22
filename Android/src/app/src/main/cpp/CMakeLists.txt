cmake_minimum_required(VERSION 3.22)
project(qwen_image LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# sd.cpp's translation units (tokenizer tables, model definitions) are large; keep the
# native compile pool modest so phones/laptops with 16 GB RAM do not thrash.
set(CMAKE_JOB_POOLS compile=3 link=2)
set(CMAKE_JOB_POOL_COMPILE compile)
set(CMAKE_JOB_POOL_LINK link)

# ── stable-diffusion.cpp source ────────────────────────────────────────────────
# Resolution order:
#   1. -DSD_CPP_SOURCE_DIR=<dir>  (local checkout / offline CI)
#   2. src/main/cpp/sd.cpp/       (gitignored; optional manual checkout)
#   3. FetchContent of the pinned upstream tag (first build needs network)
if(NOT DEFINED SD_CPP_SOURCE_DIR)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sd.cpp/CMakeLists.txt")
    set(SD_CPP_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/sd.cpp")
  endif()
endif()

if(DEFINED SD_CPP_SOURCE_DIR AND EXISTS "${SD_CPP_SOURCE_DIR}/CMakeLists.txt")
  set(SD_CPP_DIR "${SD_CPP_SOURCE_DIR}")
  message(STATUS "qwen_image: using stable-diffusion.cpp at ${SD_CPP_DIR}")
else()
  include(FetchContent)
  set(SD_CPP_TAG "master-1282-96eeca1")
  FetchContent_Declare(
    sd_cpp
    URL "https://codeload.github.com/leejet/stable-diffusion.cpp/tar.gz/refs/tags/${SD_CPP_TAG}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_GetProperties(sd_cpp)
  if(NOT sd_cpp_POPULATED)
    message(STATUS "qwen_image: downloading stable-diffusion.cpp ${SD_CPP_TAG} (first build only)")
    FetchContent_Populate(sd_cpp)
  endif()
  set(SD_CPP_DIR "${sd_cpp_SOURCE_DIR}")
endif()

# stable-diffusion.cpp uses a patched ggml fork as a git submodule, and GitHub source
# tarballs do not contain submodule contents. Use a local ggml checkout when present,
# otherwise fetch the pinned fork commit alongside the engine.
if(NOT DEFINED SD_GGML_SOURCE_DIR)
  if(EXISTS "${SD_CPP_DIR}/ggml/CMakeLists.txt")
    set(SD_GGML_SOURCE_DIR "${SD_CPP_DIR}/ggml")
  else()
    include(FetchContent)
    set(SD_GGML_COMMIT "a40bdf1511f543cf722e34be2378e80351c90835")
    FetchContent_Declare(
      sd_ggml
      URL "https://codeload.github.com/leejet/ggml/tar.gz/${SD_GGML_COMMIT}"
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_GetProperties(sd_ggml)
    if(NOT sd_ggml_POPULATED)
      message(STATUS "qwen_image: downloading leejet/ggml ${SD_GGML_COMMIT} (first build only)")
      FetchContent_Populate(sd_ggml)
    endif()
    set(SD_GGML_SOURCE_DIR "${sd_ggml_SOURCE_DIR}")
  endif()
endif()
set(SD_GGML_SOURCE_DIR "${SD_GGML_SOURCE_DIR}" CACHE PATH "sd.cpp ggml source directory" FORCE)
message(STATUS "qwen_image: using ggml at ${SD_GGML_SOURCE_DIR}")

# ── stable-diffusion.cpp build options (image generation only, CPU backend) ──
set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(SD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SD_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(SD_OPENSSL OFF CACHE BOOL "" FORCE)
set(SD_WEBP OFF CACHE BOOL "" FORCE)
set(SD_WEBM OFF CACHE BOOL "" FORCE)
set(SD_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SD_BUILD_SHARED_GGML_LIB OFF CACHE BOOL "" FORCE)
set(SD_BUILD_PCH OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

add_subdirectory("${SD_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/sd.cpp" EXCLUDE_FROM_ALL)

# ── JNI bridge ────────────────────────────────────────────────────────────────
add_library(qwen_image SHARED qwen_image_jni.cpp)
target_link_libraries(qwen_image PRIVATE stable-diffusion log)
target_compile_options(qwen_image PRIVATE -fexceptions -frtti)
target_link_options(qwen_image PRIVATE -Wl,-z,max-page-size=16384)
