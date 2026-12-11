cmake_minimum_required(VERSION 3.20)
project(deepfar LANGUAGES C CXX)

if (MSVC)
    # Принудительно используем Release-версию CRT для всего проекта,
    # чтобы совпасть с Release-сборкой LibTorch.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif ()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif ()

# ============================================================
#  УМНЫЙ ВЫБОР LIBTORCH (CUDA или CPU)
# ============================================================

# Ищем CUDA Toolkit в системе. Если находим — будем использовать CUDA-версию LibTorch.
find_package(CUDAToolkit QUIET)

if (CUDAToolkit_FOUND)
    message(STATUS "deepfar: CUDA Toolkit found. Using CUDA build of LibTorch.")
    set(LIBTORCH_ROOT "D:/libs/libtorch_cu132" CACHE PATH "LibTorch root" FORCE)
else ()
    message(STATUS "deepfar: CUDA Toolkit NOT found. Using CPU build of LibTorch.")
    set(LIBTORCH_ROOT "D:/libs/libtorch_cpu" CACHE PATH "LibTorch root" FORCE)
endif ()

# Проверка, что папка реально существует
if (EXISTS "${LIBTORCH_ROOT}/share/cmake/Torch/TorchConfig.cmake")
    message(STATUS "deepfar: LibTorch found at ${LIBTORCH_ROOT}")
    list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_ROOT}")
else ()
    message(FATAL_ERROR "deepfar: LibTorch not found at ${LIBTORCH_ROOT}. Check the path.")
endif ()

if (LIBTORCH_ROOT)
    message(STATUS "deepfar: LibTorch found at ${LIBTORCH_ROOT}")
    list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_ROOT}")
else ()
    message(WARNING "deepfar: LibTorch not found in standard paths. Please set LIBTORCH_ROOT.")
endif ()

# ============================================================

set(FETCHCONTENT_BASE_DIR ${CMAKE_SOURCE_DIR}/vendor)
include(FetchContent)

add_subdirectory(common)
add_subdirectory(simulator)
add_subdirectory(model)