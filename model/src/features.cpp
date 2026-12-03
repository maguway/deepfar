#include "features.h"

namespace deepfar
{
    torch::Tensor computeSpectrogram(const torch::Tensor& audio)
    {
        const int n_fft = 2048;
        const int hop_length = 512;

        auto window = torch::hann_window(n_fft);

        // Список для хранения спектрограмм каждого канала
        std::vector<torch::Tensor> channel_specs;
        channel_specs.reserve(8);

        // Проходим по каждому из 8 каналов отдельно
        for (int ch = 0; ch < 8; ++ch)
        {
            // Берем один канал: форма [1, N]
            auto channel_audio = audio[ch].unsqueeze(0);

            // Делаем STFT для этого канала
            auto stft = torch::stft(
                channel_audio,
                static_cast<int64_t>(n_fft),
                static_cast<int64_t>(hop_length),
                static_cast<int64_t>(n_fft),
                std::optional<torch::Tensor>(window),
                false, // center
                "reflect", // pad_mode
                false, // normalized
                std::optional<bool>(true), // onesided
                std::optional<bool>(true) // return_complex
            );

            // Получаем амплитуду и убираем размерность батча: [1, 1, F, T] -> [F, T]
            auto mag = stft.abs().squeeze(0).squeeze(0);
            channel_specs.push_back(mag);
        }

        // Склеиваем 8 каналов вместе по нулевой размерности: [8, F, T]
        auto spec = torch::stack(channel_specs, 0);

        // Берем логарифм (log-magnitude)
        spec = torch::log(spec + 1e-6f);

        // Обрезаем частоты выше 8000 Гц (оставляем первые 744 бина)
        spec = spec.index({torch::indexing::Slice(), torch::indexing::Slice(0, 744), torch::indexing::Slice()});

        return spec;
    }
} // namespace deepfar
