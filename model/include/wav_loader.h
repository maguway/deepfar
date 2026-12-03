#pragma once
#include <string>
#include <torch/torch.h>

namespace deepfar
{
    // Читает 8-канальный WAV (32-bit float, 22050 Hz) и возвращает тензор [8, N].
    torch::Tensor loadWav8Ch(const std::string& filepath);
} // namespace deepfar
