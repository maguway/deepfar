# common — общая библиотека (без GUI, без LibTorch, без Eigen).
# Eigen в проекте не используется: ни один файл не включает <Eigen/...>.
add_library(common STATIC
        uca_geometry.cpp
)

target_include_directories(common PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)