#pragma once
#include <torch/torch.h>

namespace deepfar {

    // Принимает аудио [8, N], возвращает спектрограмму [8, F, T].
    torch::Tensor computeSpectrogram(const torch::Tensor& audio);

} // namespace deepfar