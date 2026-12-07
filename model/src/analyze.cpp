#define NOMINMAX
#include "wav_loader.h"
#include "features.h"
#include "net.h"
#include "doa.h"
#include <iostream>
#include <windows.h>
#include <vector>
#include <iomanip>
#include <algorithm>
#include <cmath>

// ============================================================
//  analyze.exe (Multi).
//
//  Для одного WAV выводит:
//    - топ голов по уверенности (max_c sigmoid > 0.3);
//    - для каждой — argmax класс + азимут из (sin, cos);
//    - SRP-PHAT как независимый Single-азимут (для сравнения,
//      полезно на файлах с ОДНИМ объектом).
//
//  Использование:
//    analyze.exe <path_to_wav>
// ============================================================

static const char *className(int id) {
    static const char *names[deepfar::NUM_CLASSES] = {
        "Sub_Heavy", "Sub_Fast", "Sub_Stealth",
        "Sub_Rusty", "Sub_Medium", "Dolphin"
    };
    if (id < 0 || id >= deepfar::NUM_CLASSES) return "?";
    return names[id];
}

int main(int argc, char **argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::cout << "=== deepfar analyze (multi) ===\n";

    if (argc < 2) {
        std::cout << "Usage: analyze.exe <path_to_wav>\n";
        return 1;
    }

    try {
        const std::string path = argv[1];
        std::cout << "Analyzing: " << path << "\n";

        // 1. Аудио + спектрограмма.
        torch::Tensor audio = deepfar::loadWav8Ch(path);
        torch::Tensor spec = deepfar::computeSpectrogram(audio);

        // 2. Модель.
        auto model = std::make_shared<deepfar::ClassifierNet>();
        try {
            torch::load(model, "deepfar_model.pt");
        } catch (const std::exception &) {
            std::cerr << "Error: cannot load deepfar_model.pt. Train first.\n";
            return 1;
        }
        model->eval();

        // 3. Forward (без градиента).
        torch::NoGradGuard no_grad;
        auto input = spec.unsqueeze(0);
        auto out = model->forward(input);

        // [10, 6] и [10, 2].
        auto clsProb = torch::sigmoid(out.classLogits.squeeze(0)).cpu();
        auto az = out.azimuthSinCos.squeeze(0).cpu();

        // 4. Собираем головы с уверенностью > 0.3.
        struct Det {
            int head;
            int cls;
            float conf;
            float azDeg;
        };
        std::vector<Det> dets;

        for (int h = 0; h < deepfar::MAX_OBJECTS_PER_FILE; ++h) {
            int bestC = 0;
            float bestP = -1.0f;
            for (int c = 0; c < deepfar::NUM_CLASSES; ++c) {
                const float p = clsProb[h][c].item<float>();
                if (p > bestP) {
                    bestP = p;
                    bestC = c;
                }
            }
            if (bestP <= 0.3f) continue;

            const float s = az[h][0].item<float>();
            const float co = az[h][1].item<float>();
            float azDeg = std::atan2(s, co) * 180.0f / 3.14159265358979323846f;
            if (azDeg < 0.0f) azDeg += 360.0f;

            dets.push_back({h, bestC, bestP, azDeg});
        }

        std::sort(dets.begin(), dets.end(),
                  [](const Det &a, const Det &b) { return a.conf > b.conf; });

        // 5. Вывод.
        std::cout << "\n--- DETECTIONS (" << dets.size() << ") ---\n";
        if (dets.empty()) {
            std::cout << "  (no confident objects; ocean only)\n";
        } else {
            std::cout << "  head  class         conf    azimuth\n";
            std::cout << "  ----  ------------  ------  --------\n";
            for (const auto &d: dets) {
                std::cout << "  " << std::setw(4) << d.head
                        << "  " << std::setw(12) << std::left
                        << className(d.cls) << std::right
                        << "  " << std::fixed << std::setprecision(3)
                        << d.conf
                        << "  " << std::setw(7) << std::setprecision(1)
                        << d.azDeg << "\u00b0\n";
            }
        }

        // 6. SRP-PHAT (Single-азимут, для сравнения).
        try {
            const float srpAz = deepfar::computeSRP_PHAT(audio);
            std::cout << "\nSRP-PHAT azimuth: " << std::fixed
                    << std::setprecision(1) << srpAz << "\u00b0"
                    << "  (reliable for a single dominant object)\n";
        } catch (const std::exception &e) {
            std::cerr << "SRP-PHAT failed: " << e.what() << "\n";
        }
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
