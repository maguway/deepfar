#include "net.h"

namespace deepfar {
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
    // Классы: GAP + global max (как было). Азимут: пространственная карта 4x4
    // после adaptive_avg_pool2d, чтобы голова видела ЛОКАЛЬНУЮ структуру,
    // а не только глобальное среднее. 128 * 4 * 4 = 2048.
    static constexpr int kClsFeatDim = kUseMaxPool ? 256 : 128;
    static constexpr int kAzFeatDim = 128 * 4 * 4; // 2048

    ClassifierNet::ClassifierNet() {
        conv1 = torch::nn::Conv2d(torch::nn::Conv2dOptions(kInputChannels, 32, 3).padding(1));
        conv2 = torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 64, 3).padding(1));
        conv3 = torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 128, 3).padding(1));
        classifier = torch::nn::Linear(kClsFeatDim, MAX_OBJECTS_PER_FILE * NUM_CLASSES);
        azimuthHead = torch::nn::Linear(kAzFeatDim, MAX_OBJECTS_PER_FILE * 2);

        register_module("conv1", conv1);
        register_module("conv2", conv2);
        register_module("conv3", conv3);
        register_module("classifier", classifier);
        register_module("azimuthHead", azimuthHead);
    }

    NetOutput ClassifierNet::forward(torch::Tensor x) {
        x = torch::relu(conv1->forward(x));
        x = torch::max_pool2d(x, 2);

        x = torch::relu(conv2->forward(x));
        x = torch::max_pool2d(x, 2);

        x = torch::relu(conv3->forward(x));
        x = torch::max_pool2d(x, 2);

        // --- Голова классов: GAP + global max (как было) ---
        torch::Tensor clsFeat = x.mean(3).mean(2); // [B, 128]
        if (kUseMaxPool)
        {
            auto mx = std::get<0>(x.max(3)); // [B, 128, H]
            mx = std::get<0>(mx.max(2)); // [B, 128]
            clsFeat = torch::cat({clsFeat, mx}, 1); // [B, 256]
        }

        // --- Голова азимута: пространственная карта 4x4 ---
        // mean(3).mean(2) теряет ЛОКАЛЬНУЮ структуру (где на [F,T] объект),
        // а азимут — пространственное свойство. Adaptive avg pool до 4x4
        // сохраняет грубую карту «где что», голова азимута видит её целиком.
        torch::Tensor azFeat = torch::adaptive_avg_pool2d(x, {4, 4}); // [B, 128, 4, 4]
        azFeat = azFeat.flatten(1); // [B, 2048]

        NetOutput out;
        out.classLogits = classifier->forward(clsFeat)
                                    .view({clsFeat.size(0), MAX_OBJECTS_PER_FILE, NUM_CLASSES});
        out.azimuthSinCos = azimuthHead->forward(azFeat)
                                       .view({azFeat.size(0), MAX_OBJECTS_PER_FILE, 2});
        return out;
    }
} // namespace deepfar
