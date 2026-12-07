#define NOMINMAX
#include <torch/torch.h>
#include <iostream>
#include <chrono>
#include <windows.h>
#include <cuda_runtime.h>

#include "net.h"
#include "features.h"

using Clock = std::chrono::high_resolution_clock;

static double ms(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int main()
{
    SetConsoleOutputCP(CP_UTF8);
    std::cout << "=== CUDA microbench (STFT parts) ===\n";

    if (!torch::cuda::is_available())
    {
        std::cout << "CUDA NOT available\n";
        return 1;
    }
    torch::Device dev(torch::kCUDA);
    std::cout << "CUDA device: " << dev << "\n";

    // Имитация реального входа: [B=8, CH=8, N=110250].
    const int64_t B = 8, CH = 8, N = 110250;
    const int64_t n_fft = 2048, hop = 512, pad = n_fft / 2;

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto a = torch::randn({B, CH, N}, opts);
    std::cout << "input: [" << B << "," << CH << "," << N << "] on "
        << a.device() << "\n";

    // --- 1. reflection_pad1d ---
    {
        auto t0 = Clock::now();
        auto p = torch::reflection_pad1d(a, {pad, pad});
        auto t1 = Clock::now();
        std::cout << "[1] reflection_pad1d  "
            << ms(t0, t1) << " ms   out=" << p.sizes()
            << " dev=" << p.device() << "\n";
    }

    // --- 2. unfold ---
    torch::Tensor aPad = torch::reflection_pad1d(a, {pad, pad});
    torch::Tensor frames;
    {
        auto t0 = Clock::now();
        frames = aPad.unfold(2, n_fft, hop);
        auto t1 = Clock::now();
        std::cout << "[2] unfold            "
            << ms(t0, t1) << " ms   out=" << frames.sizes()
            << " dev=" << frames.device() << "\n";
    }

    // --- 3. window multiply ---
    {
        auto window = torch::hann_window(n_fft, true, opts);
        auto t0 = Clock::now();
        auto w = frames * window;
        auto t1 = Clock::now();
        std::cout << "[3] window multiply   "
            << ms(t0, t1) << " ms   out=" << w.sizes()
            << " dev=" << w.device() << "\n";
    }

    // --- 4. fft::rfft ---
    {
        auto window = torch::hann_window(n_fft, true, opts);
        auto w = frames * window;
        auto t0 = Clock::now();
        auto spec = torch::fft::rfft(w, n_fft, -1, "backward");
        auto t1 = Clock::now();
        std::cout << "[4] fft::rfft         "
            << ms(t0, t1) << " ms   out=" << spec.sizes()
            << " dev=" << spec.device() << "\n";
    }

    // --- 5. torch::stft (эталон: висит или нет) ---
    {
        auto x = a.select(1, 0); // [B, N]
        auto window = torch::hann_window(n_fft, true, opts);
        auto t0 = Clock::now();
        auto spec = torch::stft(x, n_fft, hop, n_fft,
                                std::optional<torch::Tensor>(window),
                                false, "reflect", false,
                                std::optional<bool>(true),
                                std::optional<bool>(true));
        auto t1 = Clock::now();
        std::cout << "[5] torch::stft       "
            << ms(t0, t1) << " ms   out=" << spec.sizes()
            << " dev=" << spec.device() << "\n";
    }

    // --- 6. Синхронизация (проверка, что всё реально дошло до GPU) ---
    {
        auto t0 = Clock::now();
        cudaDeviceSynchronize();
        auto t1 = Clock::now();
        std::cout << "[6] cudaDeviceSync    " << ms(t0, t1) << " ms\n";
    }

    // --- 7. model forward ---
    {
        auto model = std::make_shared<deepfar::ClassifierNet>();
        model->to(dev);
        model->eval();

        auto spec = deepfar::computeSpectrogram(a);
        std::cout << "[7a] spec shape: " << spec.sizes()
            << " dev=" << spec.device() << "\n";
        std::cout << "[7e] input dev:     " << spec.device() << "\n";
        std::cout << "[7f] input contig:  " << spec.is_contiguous() << "\n";
        std::cout << "[7d] conv1 dev:     "
            << model->named_parameters()["conv1.weight"].device() << "\n";

        cudaDeviceSynchronize();
        auto t0 = Clock::now();
        torch::NoGradGuard ng;

        auto x1 = torch::relu(model->conv1->forward(spec));
        auto x2 = torch::max_pool2d(x1, 2);
        auto x3 = torch::relu(model->conv2->forward(x2));
        cudaDeviceSynchronize();
        auto tp0 = Clock::now();
        auto x4 = torch::max_pool2d(x3, 2);
        cudaDeviceSynchronize();
        std::cout << "[7j] maxpool(64ch)   " << ms(tp0, Clock::now()) << " ms  out="
                  << x4.sizes() << "\n";
        auto x5 = torch::relu(model->conv3->forward(x4));
        cudaDeviceSynchronize();
        auto tp1 = Clock::now();
        auto x6 = torch::max_pool2d(x5, 2);
        cudaDeviceSynchronize();
        std::cout << "[7k] maxpool(128ch)  " << ms(tp1, Clock::now()) << " ms  out="
                  << x6.sizes() << "\n";
        auto x7 = x6.mean(3).mean(2);

        cudaDeviceSynchronize();
        auto t1 = Clock::now();

        std::cout << "[7] manual forward   " << ms(t0, t1) << " ms\n";
    }

    // --- 8. cuDNN check ---
    std::cout << "[8] cudnn available: "
        << (torch::cuda::cudnn_is_available() ? "YES" : "NO") << "\n";

    // --- 9. Conv2d изолированно ---
    {
        auto conv = torch::nn::Conv2d(torch::nn::Conv2dOptions(8, 32, 3).padding(1));
        conv->to(dev);
        auto x = torch::randn({8, 8, 744, 216}, opts);
        cudaDeviceSynchronize();
        auto t0 = Clock::now();
        auto y = conv->forward(x);
        cudaDeviceSynchronize();
        auto t1 = Clock::now();
        std::cout << "[9] Conv2d(8->32)     " << ms(t0, t1) << " ms  out="
            << y.sizes() << "\n";
    }

    // --- 10. features по блокам ---
    {
        auto x = torch::randn({8, 8, 744, 216}, opts);

        auto c1 = torch::nn::Conv2d(torch::nn::Conv2dOptions(8, 32, 3).padding(1));
        c1->to(dev);
        cudaDeviceSynchronize();
        auto t0 = Clock::now();
        auto y1 = c1->forward(x);
        cudaDeviceSynchronize();
        std::cout << "[10a] conv1         " << ms(t0, Clock::now()) << " ms\n";

        auto r1 = torch::relu(y1);
        cudaDeviceSynchronize();
        t0 = Clock::now();
        auto p1 = torch::max_pool2d(r1, 2);
        cudaDeviceSynchronize();
        std::cout << "[10b] relu+maxpool1 " << ms(t0, Clock::now()) << " ms  out="
            << p1.sizes() << "\n";

        auto c2 = torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 64, 3).padding(1));
        c2->to(dev);
        cudaDeviceSynchronize();
        t0 = Clock::now();
        auto y2 = c2->forward(p1);
        cudaDeviceSynchronize();
        std::cout << "[10c] conv2         " << ms(t0, Clock::now()) << " ms\n";

        auto p2 = torch::max_pool2d(torch::relu(y2), 2);
        cudaDeviceSynchronize();
        t0 = Clock::now();
        auto c3 = torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 128, 3).padding(1));
        c3->to(dev);
        auto y3 = c3->forward(p2);
        cudaDeviceSynchronize();
        std::cout << "[10d] conv3         " << ms(t0, Clock::now()) << " ms\n";
    }

    std::cout << "\nDONE.\n";
    return 0;
}
