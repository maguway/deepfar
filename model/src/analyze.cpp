#define NOMINMAX
#include "wav_loader.h"
#include "features.h"
#include "net.h"
#include "doa.h"
#include <iostream>
#include <windows.h>
#include <vector>
#include <iomanip>

int main(int argc, char **argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::cout << "=== deepfar analyze v2.0 (SRP-PHAT enabled) ===\n";

    if (argc < 2) {
        std::cout << "Usage: analyze.exe <path_to_wav>\n";
        return 1;
    }

    try {
        std::string path = argv[1];
        std::cout << "Analyzing: " << path << "\n";

        // 1. Загрузка аудио и вычисление спектрограммы
        torch::Tensor audio = deepfar::loadWav8Ch(path);
        torch::Tensor spec = deepfar::computeSpectrogram(audio);

        // 2. Загрузка обученной модели
        auto model = std::make_shared<deepfar::ClassifierNet>();
        try {
            torch::load(model, "deepfar_model.pt");
        } catch (const std::exception &e) {
            std::cerr << "Error: Could not load deepfar_model.pt. Train the model first!\n";
            return 1;
        }
        model->eval();

        // 3. Предсказание класса
        torch::NoGradGuard no_grad;
        auto input = spec.unsqueeze(0);
        torch::Tensor output = model->forward(input);
        auto probs = torch::softmax(output, 1).squeeze();

        auto max_result = probs.max(0);
        int best_class = std::get<1>(max_result).item<int>();
        float confidence = std::get<0>(max_result).item<float>();

        std::vector<std::string> class_names = {
            "Sub_Heavy", "Sub_Fast", "Sub_Stealth", "Sub_Rusty", "Sub_Medium", "Dolphin", "OceanNoise"
        };

        // 4. Предсказание азимута (SRP-PHAT)
        float azimuth = deepfar::computeSRP_PHAT(audio);

        // 5. Вывод результата
        std::cout << "\n--- ANALYSIS RESULT ---\n";
        std::cout << "Class:      " << class_names[best_class]
                << " (" << std::fixed << std::setprecision(1) << (confidence * 100.0f) << "% confidence)\n";
        std::cout << "Azimuth:    " << std::fixed << std::setprecision(1) << azimuth << " degrees\n";
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
