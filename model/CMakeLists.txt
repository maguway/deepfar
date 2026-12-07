# ============================================================
#  model/ — нейросетевая часть проекта deepfar.
# ============================================================

# --- LibTorch ---
find_package(Torch REQUIRED)

message(STATUS "deepfar: LibTorch found")
message(STATUS "deepfar: Torch_DIR = ${Torch_DIR}")
message(STATUS "deepfar: Torch_VERSION = ${Torch_VERSION}")

# ============================================================
#  nlohmann/json — single-header, лежит в D:\libs\nlohmann\json.hpp.
# ============================================================
set(LIBS_ROOT "D:/libs" CACHE PATH "Root for external libs")
set(JSON_INCLUDE_DIR "${LIBS_ROOT}")
set(JSON_HEADER "${LIBS_ROOT}/nlohmann/json.hpp")

if (NOT EXISTS "${JSON_HEADER}")
    message(FATAL_ERROR "deepfar: ${JSON_HEADER} not found.")
endif ()

file(SIZE "${JSON_HEADER}" JSON_SIZE)
if (JSON_SIZE LESS 100000)
    message(FATAL_ERROR "deepfar: ${JSON_HEADER} is ${JSON_SIZE} bytes — looks empty/corrupted.")
endif ()

message(STATUS "deepfar: nlohmann/json.hpp OK (${JSON_SIZE} bytes) at ${JSON_HEADER}")

# ============================================================
#  model_core — статическая библиотека БЕЗ main().
#
#  ВАЖНО: сюда НЕЛЬЗЯ класть .cpp с main() (eval_main.cpp,
#  train.cpp, analyze.cpp, test_cuda.cpp). Иначе main() попадёт
#  в библиотеку и при линковке с любым exe получим duplicate symbol.
# ============================================================
add_library(model_core STATIC
        src/wav_loader.cpp
        src/features.cpp
        src/doa.cpp
        src/net.cpp
        src/dataset.cpp
        src/eval.cpp
        src/hungarian.cpp
)

target_include_directories(model_core PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(model_core PUBLIC
        common
        ${TORCH_LIBRARIES}
)

target_include_directories(model_core PUBLIC
        ${JSON_INCLUDE_DIR}
)

target_compile_features(model_core PUBLIC cxx_std_17)

# ============================================================
#  Исполняемые файлы. У каждого — РОВНО ОДИН .cpp с main().
# ============================================================

# --- train.exe ---
add_executable(train src/train.cpp)
target_link_libraries(train PRIVATE model_core)

# --- analyze.exe ---
add_executable(analyze src/analyze.cpp)
target_link_libraries(analyze PRIVATE model_core)

# --- eval.exe ---
add_executable(eval src/eval_main.cpp)
target_link_libraries(eval PRIVATE model_core)

# --- test_cuda.exe (диагностика CUDA, потом удалить) ---
add_executable(test_cuda src/test_cuda.cpp)
target_link_libraries(test_cuda PRIVATE model_core)

# ============================================================
#  Windows: копируем DLL LibTorch рядом с каждым .exe.
# ============================================================
if (WIN32)
    foreach (tgt train analyze eval test_cuda)
        add_custom_command(TARGET ${tgt} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${TORCH_INSTALL_PREFIX}/lib"
                "$<TARGET_FILE_DIR:${tgt}>"
        )
    endforeach ()
endif ()