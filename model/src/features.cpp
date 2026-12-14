#include "features.h"

namespace deepfar {
    // ============================================================
    //  Признаки для сети. Для каждого кадра STFT и частотного бина:
    //
    //    каналы [0 .. CH-1]          log|S_c|                 амплитуда каждого канала
    //    каналы [CH .. 2*CH-2]       cos( arg(S_c * conj(S_0)) )   разность фаз канал c / канал 0
    //    каналы [2*CH-1 .. 3*CH-3]   sin( arg(S_c * conj(S_0)) )
    //
    //  При CH = 8: 8 + 7 + 7 = 22 канала (net.cpp: kInputChannels).
    //
    //  ЗАЧЕМ ФАЗЫ. Симулятор (propagation.cpp) разносит источник по каналам
    //  ЧИСТОЙ задержкой: s_i(t) = s(t - dt_i), dt_i = -R*cos(theta - phi_i)/c.
    //  Амплитуды каналов одинаковы, задержка не превышает 2R/c ~ 0.67 мс
    //  (~7 отсчётов при 22050 Гц). Такой сдвиг почти не меняет |STFT| в окне
    //  2048 отсчётов, поэтому по одним модулям азимут восстановить нельзя.
    //  Он целиком закодирован в разности фаз между каналами:
    //      arg(S_c * conj(S_0)) = -2*pi*f*(dt_c - dt_0).
    //
    //  Фазу считаем ОТНОСИТЕЛЬНО канала 0: так исчезает неизвестная начальная
    //  фаза источника, остаётся только зависимость от азимута. Берём cos и sin,
    //  а не сам угол: нет скачка на границе +-pi.
    //
    //  Размер выхода: [B, 22, 744, nFrames] (или [22, 744, nFrames] без батча).
    // ============================================================
    torch::Tensor computeSpectrogram(const torch::Tensor &audio) {
        using torch::indexing::Slice;

        constexpr int64_t n_fft = 2048;
        constexpr int64_t hop = 512;
        constexpr int64_t pad = n_fft / 2;
        constexpr int64_t kFreqBins = 1025; // полный rfft-спектр: 0..fs/2 (~11 кГц) // было 744 ~8 кГц при fs = 22050

        torch::Tensor a = audio;
        bool hadBatch = (a.dim() == 3);
        if (!hadBatch) a = a.unsqueeze(0);

        const int64_t CH = a.size(1);

        auto opts = torch::TensorOptions().dtype(a.dtype()).device(a.device());

        // reflect-pad по последней оси: [B, CH, N] -> [B, CH, N + 2*pad]
        auto aPad = torch::reflection_pad1d(a, {pad, pad});

        // Окно Ханна (periodic, как в stft).
        auto window = torch::hann_window(n_fft, /*periodic=*/true, opts);

        // Нарезаем на фреймы: [B, CH, nFrames, n_fft]
        auto frames = aPad.unfold(2, n_fft, hop) * window;

        // rfft по последней оси: [B, CH, nFrames, 1025] complex.
        auto spec = torch::fft::rfft(frames, /*n=*/n_fft, /*dim=*/-1,
                                     /*norm=*/"backward");

        // Нужны только первые 744 бина — режем сразу, дальше работы меньше.
        spec = spec.index({Slice(), Slice(), Slice(), Slice(0, kFreqBins)});

        // --- Амплитуда: log|S_c| ---
        auto logMag = torch::log(spec.abs() + 1e-6f); // [B, CH, T, F]

        // --- Разности фаз СОСЕДНИХ каналов (c, c+1 по кругу) ---
        // Для UCA канал 0 — не центр: arg(S_c * conj(S_0)) при больших углах
        // заворачивается на ±pi, и азимут восстанавливается неоднозначно.
        // Соседние каналы разнесены на 2*pi/CH по кольцу, задержка между ними
        // мала (<= 2R/c * sin(pi/CH)), фазовый сдвиг однозначен на всех частотах.
        auto s0 = spec.index({Slice(), Slice(0, CH - 1)}); // [B, CH-1, T, F]
        auto s1 = spec.index({Slice(), Slice(1, CH)}); // [B, CH-1, T, F]
        auto cross = s1 * torch::conj(s0); // [B, CH-1, T, F]
        auto crossMag = cross.abs().clamp_min(1e-12);
        auto cosD = torch::real(cross) / crossMag;
        auto sinD = torch::imag(cross) / crossMag;

        // [B, CH + 2*(CH-1), T, F] -> [B, C, F, T]
        auto feat = torch::cat({logMag, cosD, sinD}, 1);
        feat = feat.transpose(2, 3).contiguous();

        if (!hadBatch) feat = feat.squeeze(0);
        return feat;
    }
} // namespace deepfar
