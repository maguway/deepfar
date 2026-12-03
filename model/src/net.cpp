#include "net.h"

namespace deepfar
{
    ClassifierNet::ClassifierNet()
    {
        // 1. Сверточные слои (извлекают признаки)
        features = torch::nn::Sequential(
            // Вход: [B, 8, 744, 212]
            torch::nn::Conv2d(torch::nn::Conv2dOptions(8, 32, 3).padding(1)),
            torch::nn::BatchNorm2d(32),
            torch::nn::ReLU(),
            torch::nn::MaxPool2d(2), // -> [B, 32, 372, 106]

            torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 64, 3).padding(1)),
            torch::nn::BatchNorm2d(64),
            torch::nn::ReLU(),
            torch::nn::MaxPool2d(2), // -> [B, 64, 186, 53]

            torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 128, 3).padding(1)),
            torch::nn::BatchNorm2d(128),
            torch::nn::ReLU(),
            torch::nn::MaxPool2d(2) // -> [B, 128, 93, 26]
        );

        // Регистрируем слои в модуле
        register_module("features", features);

        // 2. Полносвязный слой (классификатор)
        // После сверток и Global Average Pooling у нас будет 128 признаков
        classifier = torch::nn::Linear(128, 7); // 7 классов
        register_module("classifier", classifier);
    }

    torch::Tensor ClassifierNet::forward(torch::Tensor x)
    {
        // Прогоняем через свертки
        x = features->forward(x);

        // Global Average Pooling: усредняем по высоте (F) и ширине (T)
        // [B, 128, 93, 26] -> [B, 128, 1, 1]
        x = torch::adaptive_avg_pool2d(x, {1, 1});

        // Убираем лишние размерности: [B, 128, 1, 1] -> [B, 128]
        x = x.flatten(1);

        // Получаем логиты: [B, 7]
        x = classifier->forward(x);

        return x;
    }
} // namespace deepfar
