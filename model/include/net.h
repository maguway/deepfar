#pragma once
#include <torch/torch.h>

namespace deepfar
{
    // Наша нейросеть для классификации 7 классов
    struct ClassifierNet : torch::nn::Module
    {
        ClassifierNet();

        // Принимает спектрограмму [B, 8, F, T], возвращает логиты [B, 7]
        torch::Tensor forward(torch::Tensor x);

    private:
        torch::nn::Sequential features{nullptr};
        torch::nn::Linear classifier{nullptr};
    };
} // namespace deepfar
