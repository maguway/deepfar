#include "doa.h"
#include <cmath>
#include <iostream> // Для вывода в консоль

namespace deepfar {
    float computeSRP_PHAT(const torch::Tensor &audio) {
        const int n_fft = 2048;
        const int hop_length = 512;
        const float sound_speed = 1500.0f;
        const float radius = 0.5f;
        const int fs = 22050;
        const int max_freq_bin = 372;   // ~4000 Гц — исходное значение
        // если 372: 372 × 22050 / 2048 ≈ 4005 Гц — ровно Rayleigh limit (c/(2R) = 4000/1 = 4000 Гц).
        // если 140: 140 × 22050 / 2048 ≈ 1507 Гц — ровно Rayleigh limit (c/(2R) = 1500/1 = 1500 Гц). / результат хуже

        std::cout << "[DOA] Starting SRP-PHAT...\n";

        auto window = torch::hann_window(n_fft);
        std::vector<torch::Tensor> stfts;
        for (int ch = 0; ch < 8; ++ch) {
            auto stft = torch::stft(
                audio[ch].unsqueeze(0),
                static_cast<int64_t>(n_fft),
                static_cast<int64_t>(hop_length),
                static_cast<int64_t>(n_fft),
                std::optional<torch::Tensor>(window),
                false, "reflect", false,
                std::optional<bool>(true), std::optional<bool>(true)
            );
            stfts.push_back(stft);
        }
        std::cout << "[DOA] STFT done. Ref shape: " << stfts[0].sizes() << "\n";

        std::vector<torch::Tensor> phat_specs;
        auto ref = stfts[0];
        for (int ch = 1; ch < 8; ++ch) {
            auto cross = stfts[ch] * ref.conj();
            auto mag = cross.abs() + 1e-10;
            auto phat = cross / mag;

            // Обрезаем: [1, 1025, 212] -> [372, 212]
            auto sliced = phat.index({
                torch::indexing::Slice(), torch::indexing::Slice(0, max_freq_bin), torch::indexing::Slice()
            });
            sliced = sliced.squeeze(0); // Убираем размерность батча
            phat_specs.push_back(sliced);
        }
        std::cout << "[DOA] PHAT spec[0] shape: " << phat_specs[0].sizes() << "\n";

        float best_angle = 0.0f;
        float max_response = -1e9f;

        auto freqs = torch::linspace(0, fs / 2.0, n_fft / 2 + 1).index({torch::indexing::Slice(0, max_freq_bin)});
        std::cout << "[DOA] Freqs shape: " << freqs.sizes() << "\n";

        for (int angle = 0; angle < 360; ++angle) {
            float theta_rad = angle * M_PI / 180.0f;
            float response = 0.0f;

            for (int ch = 1; ch < 8; ++ch) {
                float phi = 2.0f * M_PI * ch / 8.0f;
                // Относительная задержка: задержка канала ch МИНУС задержка канала 0
                float phi0 = 0.0f; // phi для канала 0
                float dt_ch = -radius * std::cos(theta_rad - phi) / sound_speed;
                float dt_0  = -radius * std::cos(theta_rad - phi0) / sound_speed;
                float delay = dt_0 - dt_ch;

                auto phase_shift = -2.0f * M_PI * freqs * delay;
                auto complex_shift = torch::polar(torch::ones_like(phase_shift), phase_shift);

                // Для первого угла и первого канала покажем размеры
                if (angle == 0 && ch == 1) {
                    std::cout << "[DOA] Debug: phat_specs[0] shape: " << phat_specs[0].sizes()
                            << ", complex_shift shape: " << complex_shift.sizes() << "\n";
                }

                auto real_part = torch::real(phat_specs[ch - 1] * complex_shift.unsqueeze(1)).sum();
                response += real_part.item<float>();
            }

            if (response > max_response) {
                max_response = response;
                best_angle = (float) angle;
            }
        }

        std::cout << "[DOA] Best angle: " << best_angle << " (max response: " << max_response << ")\n";
        return best_angle;
    }
} // namespace deepfar
