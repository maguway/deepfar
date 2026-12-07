#include "features.h"

namespace deepfar
{
    torch::Tensor computeSpectrogram(const torch::Tensor& audio)
    {
        const int64_t n_fft = 2048;
        const int64_t hop = 512;
        const int64_t pad = n_fft / 2;

        torch::Tensor a = audio;
        bool hadBatch = (a.dim() == 3);
        if (!hadBatch) a = a.unsqueeze(0);

        const int64_t B = a.size(0);
        const int64_t CH = a.size(1);

        auto opts = torch::TensorOptions().dtype(a.dtype()).device(a.device());

        // reflect-pad по последней оси: [B, CH, N] -> [B, CH, N + 2*pad]
        auto aPad = torch::reflection_pad1d(a, {pad, pad});

        // Окно Ханна (periodic, как в stft).
        auto window = torch::hann_window(n_fft, /*periodic=*/true, opts);

        // Нарезаем на фреймы: [B, CH, nFrames, n_fft]
        auto frames = aPad.unfold(2, n_fft, hop) * window;

        // rfft по последней оси: [B, CH, nFrames, F] complex
        auto spec = torch::fft::rfft(frames, /*n=*/n_fft, /*dim=*/-1,
                                     /*norm=*/"backward");
        auto mag = spec.abs();

        // [B, CH, nFrames, F] -> [B, CH, F, nFrames]
        mag = mag.transpose(2, 3).contiguous();

        mag = torch::log(mag + 1e-6f);

        // Обрезаем частоты до 744.
        mag = mag.index({
            torch::indexing::Slice(),
            torch::indexing::Slice(),
            torch::indexing::Slice(0, 744),
            torch::indexing::Slice()
        });

        if (!hadBatch) mag = mag.squeeze(0);
        return mag.contiguous();
    }
} // namespace deepfar
