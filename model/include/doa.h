#pragma once
#include <torch/torch.h>

namespace deepfar {

// Принимает аудио [8, N], возвращает наиболее вероятный азимут в градусах (0..360)
float computeSRP_PHAT(const torch::Tensor& audio);

} // namespace deepfar