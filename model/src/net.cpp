#include "net.h"

namespace deepfar
{
    // ============================================================
    //  Число входных каналов ДОЛЖНО совпадать с тем, что возвращает
    //  computeSpectrogram (features.cpp):
    //    8 (log|S|) + 7 (cos dphi) + 7 (sin dphi) = 22.
    // ============================================================
    static constexpr int kInputChannels = 22;

    // Глобальное усреднение + глобальный максимум.
    //
    // Среднее по всей карте «размывает» события, редкие во времени
    // (свист дельфина: 3–5 фраз по 0.4–0.9 с в файле на 5 с), поэтому
    // добавляем глобальный максимум: он реагирует на сам факт события.
    // Поставьте false, чтобы вернуть прежнее поведение (только среднее) —
    // удобно для сравнения «с / без» при обучении.
    static constexpr bool kUseMaxPool = true;
    static constexpr int kFeatDim = kUseMaxPool ? 256 : 128;

    ClassifierNet::ClassifierNet()
    {
        conv1 = torch::nn::Conv2d(torch::nn::Conv2dOptions(kInputChannels, 32, 3).padding(1));
        conv2 = torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 64, 3).padding(1));
        conv3 = torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 128, 3).padding(1));
        classifier = torch::nn::Linear(kFeatDim, MAX_OBJECTS_PER_FILE * NUM_CLASSES);
        // Азимут — нелинейная функция от feat (синусоидальная зависимость
        // от пространственных признаков). Линейного слоя 256->20 недостаточно:
        // AzMAE застревает на ~27° (плато с эпохи 5). Два слоя с ReLU дают
        // голове азимута нелинейную ёмкость.
        azimuthHead = torch::nn::Sequential(
            torch::nn::Linear(kFeatDim, 128),
            torch::nn::ReLU(),
            torch::nn::Linear(128, MAX_OBJECTS_PER_FILE * 2)
        );

        register_module("conv1", conv1);
        register_module("conv2", conv2);
        register_module("conv3", conv3);
        register_module("classifier", classifier);
        register_module("azimuthHead", azimuthHead);
    }

    NetOutput ClassifierNet::forward(torch::Tensor x)
    {
        x = torch::relu(conv1->forward(x));
        x = torch::max_pool2d(x, 2);

        x = torch::relu(conv2->forward(x));
        x = torch::max_pool2d(x, 2);

        x = torch::relu(conv3->forward(x));
        x = torch::max_pool2d(x, 2);

        // Глобальное усреднение (два mean по одной оси — быстро на CUDA).
        torch::Tensor feat = x.mean(3).mean(2); // [B, 128]

        if (kUseMaxPool)
        {
            // Глобальный максимум по частоте и времени.
            auto mx = std::get<0>(x.max(3)); // [B, 128, H]
            mx = std::get<0>(mx.max(2)); // [B, 128]
            feat = torch::cat({feat, mx}, 1); // [B, 256]
        }

        NetOutput out;
        out.classLogits = classifier->forward(feat)
                                    .view({feat.size(0), MAX_OBJECTS_PER_FILE, NUM_CLASSES});
        out.azimuthSinCos = azimuthHead->forward(feat)
                                       .view({feat.size(0), MAX_OBJECTS_PER_FILE, 2});
        return out;
    }
} // namespace deepfar
