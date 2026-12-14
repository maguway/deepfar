#pragma once
#include <torch/torch.h>

namespace deepfar
{
    // ============================================================
    //  ClassifierNet (Multi, per-head).
    //
    //  Вход:  спектрограмма [B, 8, F, T].
    //  Выход: NetOutput {
    //            classLogits   [B, 10, 6],   // per-head, до сигмоиды
    //            azimuthSinCos [B, 10, 2]    // per-head (sin, cos)
    //         }.
    //
    //  6 классов (multi-label, сигмоида на каждом из 6):
    //    0 Sub_Heavy, 1 Sub_Fast, 2 Sub_Stealth, 3 Sub_Rusty,
    //    4 Sub_Medium, 5 Dolphin.
    //  OceanNoise — НЕ класс: океан всегда присутствует как фон.
    //  Файл без активных объектов = все 10 голов × 6 сигмоид ≈ 0.
    //
    //  Каждая голова i (0..9) — независимый «детектор объекта»:
    //    - свои 6 логитов класса (какой класс у этого объекта);
    //    - свои (sin, cos) азимута.
    //  Голова i НЕ привязана к конкретному классу — это делает
    //  Hungarian-сопоставление в loss/eval, а не архитектура.
    //
    //  ВАЖНО: MAX_OBJECTS_PER_FILE должен совпадать с
    //  hydro::MAX_OBJECTS_PER_FILE в simulator/dataset/generator.h.
    // ============================================================

    constexpr int NUM_CLASSES = 6;
    constexpr int MAX_OBJECTS_PER_FILE = 10;

    struct NetOutput
    {
        torch::Tensor classLogits; // [B, 10, 6]
        torch::Tensor azimuthSinCos; // [B, 10, 2]
    };

    struct ClassifierNet : torch::nn::Module
    {
        ClassifierNet();

        NetOutput forward(torch::Tensor x);

    public:
        torch::nn::Conv2d conv1{nullptr};
        torch::nn::Conv2d conv2{nullptr};
        torch::nn::Conv2d conv3{nullptr};
        torch::nn::Linear classifier{nullptr};
        torch::nn::Sequential azimuthHead{nullptr};
    };
} // namespace deepfar
