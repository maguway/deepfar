#define NOMINMAX
#include "net.h"
#include "features.h"
#include "wav_loader.h"
#include "hungarian.h"
#include "train_utils.h" // НОВЫЙ код: hungarianLossBatch, BatchPrefetcher, loadTrainEntries

#include <torch/torch.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// ============================================================
//  test_cuda.exe — диагностика GPU и СРАВНЕНИЕ старого и нового
//  кода обучения.
//
//  Использование:
//    test_cuda.exe          (batch_size = 8, как в train.cpp)
//    test_cuda.exe 16       (другой batch_size)
//
//  Что измеряется (везде с cudaDeviceSynchronize — иначе замер
//  показывает лишь время ЗАПУСКА ядер, а не их выполнения):
//
//   [1] чистое время GPU на один шаг (спектрограмма + forward +
//       backward + Adam) на синтетических данных. Это «потолок»:
//       быстрее GPU считать не может.
//   [2] loss: СТАРЫЙ (сотни мелких GPU-операций) против НОВОГО
//       (векторизованный), + проверка, что значения и градиенты
//       нового совпадают с исправленным старым.
//   [3] СКВОЗНОЙ проход по реальному датасету:
//         СТАРЫЙ: чтение WAV в основном потоке + старый loss + item()
//         НОВЫЙ : prefetcher + векторизованный loss без лишних sync
//       и оценка загрузки GPU = [1] / фактическое время батча.
// ============================================================

using namespace deepfar;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static double msSince(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Синхронизация средствами LibTorch (не требует заголовков CUDA Toolkit).
static void syncGpu() { torch::cuda::synchronize(); }

// ============================================================
//  СТАРЫЙ loss (копия прежнего train.cpp) — только для сравнения.
//
//  fixNormalization = false: точное поведение старого кода.
//     В нём `loss = loss / K` стоит внутри цикла по файлам и делит
//     ВСЮ накопленную сумму (включая прошлые файлы) — вес файлов
//     в батче неравномерен. Это баг.
//  fixNormalization = true : тот же код, но нормировка по файлу.
//     Нужен, чтобы честно сверить НОВЫЙ loss по значениям.
// ============================================================
static torch::Tensor hungarianLossLegacy(
    const torch::Tensor& classLogits,
    const torch::Tensor& azPred,
    const std::vector<ObjList>& objects,
    bool fixNormalization)
{
    const int B = static_cast<int>(classLogits.size(0));
    const int N = MAX_OBJECTS_PER_FILE;
    const int C = NUM_CLASSES;

    int maxK = 0;
    for (const auto& o : objects) maxK = std::max(maxK, (int)o.size());
    if (maxK == 0)
    {
        auto target = torch::zeros_like(classLogits);
        return torch::binary_cross_entropy_with_logits(
            classLogits, target,
            torch::Tensor(), torch::Tensor(),
            torch::Reduction::Mean);
    }

    auto dev = classLogits.device();
    auto optsF = torch::TensorOptions().dtype(torch::kFloat32).device(dev);

    // «Исправленный» эталон нормирует и азимут (как новый loss); вариант с багом — нет.
    const torch::Tensor azP = fixNormalization
                                  ? torch::Tensor(azPred / azPred.norm(2, {-1}, true).clamp_min(1e-6))
                                  : azPred;

    // Сотни мелких операций индексации на GPU — главный тормоз.
    auto targets = torch::zeros({B, maxK, C}, optsF);
    auto azTrue = torch::zeros({B, maxK, 2}, optsF);
    std::vector<int> Ks(B, 0);

    for (int b = 0; b < B; ++b)
    {
        const int K = static_cast<int>(objects[b].size());
        Ks[b] = K;
        for (int j = 0; j < K; ++j)
        {
            targets[b][j][objects[b][j].first] = 1.0f;
            float s, c;
            azToSinCos(objects[b][j].second, s, c);
            azTrue[b][j][0] = s;
            azTrue[b][j][1] = c;
        }
    }

    auto logitsE = classLogits.unsqueeze(2);
    auto tgtE = targets.unsqueeze(1);
    auto bce4 = torch::binary_cross_entropy_with_logits(
        logitsE.expand({B, N, maxK, C}),
        tgtE.expand({B, N, maxK, C}),
        torch::Tensor(), torch::Tensor(),
        torch::Reduction::None);
    auto bce = bce4.mean(-1);

    auto dot = torch::matmul(azP, azTrue.transpose(1, 2));
    auto cosDist = (1.0 - dot) * 0.5;
    auto cost = bce + cosDist;

    auto costCpu = cost.detach().cpu().contiguous();
    const float* costPtr = costCpu.data_ptr<float>();
    const int maxKcost = static_cast<int>(costCpu.size(2));

    std::vector<std::vector<int>> assigns(B);
    for (int b = 0; b < B; ++b)
    {
        const int K = Ks[b];
        if (K == 0) continue;
        std::vector<std::vector<double>> cm(N, std::vector<double>(K, 0.0));
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < K; ++j)
                cm[i][j] = costPtr[(b * N + i) * maxKcost + j];
        // Тот же решатель, что и в новом коде (прежний hungarianSolve на матрице
        // N x K, N > K, зависал) — иначе тест зацикливался бы сам.
        assigns[b] = hungarianAssign(cm);
    }

    auto loss = torch::zeros({}, optsF);
    auto probs = torch::sigmoid(classLogits);

    for (int b = 0; b < B; ++b)
    {
        const int K = Ks[b];
        if (K == 0)
        {
            auto tgt0 = torch::zeros({N, C}, optsF);
            loss = loss + torch::binary_cross_entropy_with_logits(
                classLogits[b], tgt0,
                torch::Tensor(), torch::Tensor(),
                torch::Reduction::Mean);
            continue;
        }

        torch::Tensor fileLoss = torch::zeros({}, optsF);
        // bug-режим: копим прямо в общую сумму (как было);
        // fix-режим: копим в loss ТЕКУЩЕГО файла.
        torch::Tensor& acc = fixNormalization ? fileLoss : loss;

        std::vector<char> used(N, 0);
        for (int j = 0; j < K; ++j)
        {
            const int i = assigns[b][j];
            if (i < 0) continue;
            used[i] = 1;

            auto bceTerm = torch::binary_cross_entropy_with_logits(
                classLogits[b][i], targets[b][j],
                torch::Tensor(), torch::Tensor(),
                torch::Reduction::Mean);
            auto cosTerm = (1.0 - (azP[b][i] * azTrue[b][j]).sum()) * 0.5;
            acc = acc + bceTerm + cosTerm;
        }
        for (int i = 0; i < N; ++i)
        {
            if (used[i]) continue;
            acc = acc + 0.1 * probs[b][i].max();
        }
        acc = acc / static_cast<float>(K);

        if (fixNormalization) loss = loss + fileLoss;
    }

    return loss / static_cast<float>(B);
}

// ------------------------------------------------------------
//  Синтетические объекты: 0..10 на файл, как в генераторе.
// ------------------------------------------------------------
static std::vector<std::vector<ObjList>> makeObjectSets(int nSets, int B, std::mt19937& rng)
{
    std::uniform_int_distribution<int> kd(0, MAX_OBJECTS_PER_FILE);
    std::uniform_int_distribution<int> cd(0, NUM_CLASSES - 1);
    std::uniform_real_distribution<float> ad(0.0f, 359.9f);

    std::vector<std::vector<ObjList>> sets(nSets);
    for (auto& set : sets)
    {
        set.resize(B);
        for (auto& o : set)
        {
            const int k = kd(rng);
            for (int i = 0; i < k; ++i) o.emplace_back(cd(rng), ad(rng));
        }
    }
    return sets;
}

// ------------------------------------------------------------
//  [1] Чистое время GPU на шаг обучения.
// ------------------------------------------------------------
static double benchGpuCompute(torch::Device dev, int B)
{
    auto model = std::make_shared<ClassifierNet>();
    model->to(dev);
    model->train();
    torch::optim::Adam opt(model->parameters(), torch::optim::AdamOptions(1e-3));

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto audio = torch::randn({B, 8, 110250}, opts); // 5 с @ 22050 Гц

    const int warm = 3, iters = 10;
    double tSpec = 0, tFwd = 0, tBwd = 0;

    for (int it = 0; it < warm + iters; ++it)
    {
        syncGpu();
        auto t0 = Clock::now();
        auto spec = computeSpectrogram(audio);
        syncGpu();
        const double a = msSince(t0);

        t0 = Clock::now();
        opt.zero_grad();
        auto out = model->forward(spec);
        auto loss = out.classLogits.mean() + out.azimuthSinCos.mean();
        syncGpu();
        const double b = msSince(t0);

        t0 = Clock::now();
        loss.backward();
        opt.step();
        syncGpu();
        const double c = msSince(t0);

        if (it >= warm)
        {
            tSpec += a;
            tFwd += b;
            tBwd += c;
        }
    }
    tSpec /= iters;
    tFwd /= iters;
    tBwd /= iters;

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "  спектрограмма (GPU):      " << std::setw(8) << tSpec << " ms\n";
    std::cout << "  forward:                  " << std::setw(8) << tFwd << " ms\n";
    std::cout << "  backward + Adam step:     " << std::setw(8) << tBwd << " ms\n";
    std::cout << "  ИТОГО чистый шаг GPU:     " << std::setw(8) << (tSpec + tFwd + tBwd)
        << " ms   <- быстрее GPU считать не может\n";
    return tSpec + tFwd + tBwd;
}

// ------------------------------------------------------------
//  [2] loss: время и проверка эквивалентности.
// ------------------------------------------------------------
using LossFn = std::function<torch::Tensor(const torch::Tensor&, const torch::Tensor&,
                                           const std::vector<ObjList>&)>;

static double benchLoss(const LossFn& fn,
                        const torch::Tensor& logits,
                        const torch::Tensor& az,
                        const std::vector<std::vector<ObjList>>& sets,
                        int iters)
{
    for (int i = 0; i < 3; ++i)
    {
        auto l = fn(logits, az, sets[i % sets.size()]);
        l.backward();
    }
    syncGpu();
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
    {
        auto l = fn(logits, az, sets[i % sets.size()]);
        l.backward();
    }
    syncGpu();
    return msSince(t0) / iters;
}

struct LossBenchResult
{
    double oldMs = 0.0;
    double newMs = 0.0;
};

static LossBenchResult benchLossSection(torch::Device dev, int B)
{
    std::mt19937 rng(123);
    const auto sets = makeObjectSets(8, B, rng);

    auto optsF = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto lg0 = torch::randn({B, MAX_OBJECTS_PER_FILE, NUM_CLASSES}, optsF);
    auto az0 = torch::randn({B, MAX_OBJECTS_PER_FILE, 2}, optsF);

    // --- Проверка корректности ---
    auto leaf = [](const torch::Tensor& t)
    {
        auto x = t.detach().clone();
        x.set_requires_grad(true);
        return x;
    };

    auto l1 = leaf(lg0), a1 = leaf(az0);
    auto l2 = leaf(lg0), a2 = leaf(az0);
    auto l3 = leaf(lg0), a3 = leaf(az0);

    auto lossBug = hungarianLossLegacy(l1, a1, sets[0], false);
    auto lossFix = hungarianLossLegacy(l2, a2, sets[0], true);
    auto lossNew = hungarianLossBatch(l3, a3, sets[0]);
    lossFix.backward();
    lossNew.backward();

    const float vBug = lossBug.item<float>();
    const float vFix = lossFix.item<float>();
    const float vNew = lossNew.item<float>();
    const float dGrad = std::max(
        (l2.grad() - l3.grad()).abs().max().item<float>(),
        (a2.grad() - a3.grad()).abs().max().item<float>());

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "  значения loss на одних и тех же данных:\n";
    std::cout << "    старый (как был, с багом нормировки): " << vBug << "\n";
    std::cout << "    старый (исправл. нормировка по файлу и азимута): " << vFix << "\n";
    std::cout << "    НОВЫЙ (векторизованный):               " << vNew << "\n";
    std::cout << "    |исправленный старый - новый|          = "
        << std::scientific << std::setprecision(2) << std::fabs(vFix - vNew)
        << ",  max|Δ градиента| = " << dGrad << "\n";
    const bool same = std::fabs(vFix - vNew) < 1e-4f && dGrad < 1e-4f;
    std::cout << "    -> " << (same
                                  ? "НОВЫЙ loss совпадает с исправленным старым (значения и градиенты)."
                                  : "ВНИМАНИЕ: расхождение! Проверьте реализацию.")
        << "\n";
    if (std::fabs(vBug - vFix) > 1e-4f)
        std::cout << "    -> старый loss с багом отличается: нормировка считалась не по файлам.\n";
    std::cout << "\n";

    // --- Время ---
    auto lgT = torch::randn({B, MAX_OBJECTS_PER_FILE, NUM_CLASSES},
                            optsF.requires_grad(true));
    auto azT = torch::randn({B, MAX_OBJECTS_PER_FILE, 2}, optsF.requires_grad(true));

    LossBenchResult r;
    r.oldMs = benchLoss(
        [](const torch::Tensor& a, const torch::Tensor& b, const std::vector<ObjList>& o)
        {
            return hungarianLossLegacy(a, b, o, false);
        },
        lgT, azT, sets, 20);
    r.newMs = benchLoss(
        [](const torch::Tensor& a, const torch::Tensor& b, const std::vector<ObjList>& o)
        {
            return hungarianLossBatch(a, b, o);
        },
        lgT, azT, sets, 20);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  loss forward+backward, мс на батч (B=" << B << "):\n";
    std::cout << "    СТАРЫЙ: " << std::setw(8) << r.oldMs << " ms\n";
    std::cout << "    НОВЫЙ : " << std::setw(8) << r.newMs << " ms   (в "
        << std::setprecision(1) << (r.oldMs / std::max(1e-9, r.newMs)) << " раз быстрее)\n";
    return r;
}

// ------------------------------------------------------------
//  [3] Сквозные проходы по реальному датасету.
// ------------------------------------------------------------
static double benchLoaderOnly(const std::vector<TrainEntry>& entries,
                              const std::vector<size_t>& order,
                              int bs, int nBatches)
{
    auto t0 = Clock::now();
    for (int bi = 0; bi < nBatches; ++bi)
    {
        std::vector<torch::Tensor> specs;
        for (int k = 0; k < bs; ++k)
            specs.push_back(loadWav8Ch("dataset/" + entries[order[bi * bs + k]].file));
        auto audio = torch::stack(specs);
        (void)audio;
    }
    return msSince(t0) / nBatches;
}

static double runPipelineOld(const std::vector<TrainEntry>& entries,
                             const std::vector<size_t>& order,
                             torch::Device dev, int bs, int nBatches)
{
    auto model = std::make_shared<ClassifierNet>();
    model->to(dev);
    model->train();
    torch::optim::Adam opt(model->parameters(), torch::optim::AdamOptions(1e-3));

    float sink = 0.0f;
    syncGpu();
    auto t0 = Clock::now();
    for (int bi = 0; bi < nBatches; ++bi)
    {
        // Чтение файлов в основном потоке — GPU в это время простаивает.
        std::vector<torch::Tensor> specs;
        std::vector<ObjList> objs;
        for (int k = 0; k < bs; ++k)
        {
            const auto& te = entries[order[bi * bs + k]];
            specs.push_back(loadWav8Ch("dataset/" + te.file));
            objs.push_back(te.objects);
        }
        auto audio = torch::stack(specs).to(dev);
        auto inputs = computeSpectrogram(audio);

        opt.zero_grad();
        auto out = model->forward(inputs);
        auto loss = hungarianLossLegacy(out.classLogits, out.azimuthSinCos, objs, false);
        loss.backward();
        opt.step();
        sink += loss.item<float>(); // sync на каждом батче, как было
    }
    syncGpu();
    (void)sink;
    return msSince(t0) / nBatches;
}

static double runPipelineNew(const std::vector<TrainEntry>& entries,
                             const std::vector<size_t>& order,
                             torch::Device dev, int bs, int nBatches)
{
    auto model = std::make_shared<ClassifierNet>();
    model->to(dev);
    model->train();
    torch::optim::Adam opt(model->parameters(), torch::optim::AdamOptions(1e-3));

    std::vector<size_t> sub(order.begin(), order.begin() + static_cast<size_t>(nBatches) * bs);
    torch::Tensor runLoss = torch::zeros({}, dev);

    syncGpu();
    auto t0 = Clock::now();
    {
        BatchPrefetcher pf(entries, sub, bs, dev.is_cuda());
        Batch batch;
        while (pf.next(batch))
        {
            auto audio = batch.audio.to(dev, /*non_blocking=*/true);
            auto inputs = computeSpectrogram(audio);

            opt.zero_grad();
            auto out = model->forward(inputs);
            auto loss = hungarianLossBatch(out.classLogits, out.azimuthSinCos, batch.objs);
            loss.backward();
            opt.step();
            runLoss += loss.detach();
        }
    }
    syncGpu();
    (void)runLoss.item<float>();
    return msSince(t0) / nBatches;
}

static void chdirToProjectRoot(const char* argv0)
{
    try
    {
        const fs::path exeDir = fs::absolute(argv0).parent_path();
        const fs::path root2 = exeDir / ".." / "..";
        const fs::path root3 = exeDir / ".." / ".." / "..";
        if (fs::exists(root2 / "dataset") && fs::exists(root2 / "CMakeLists.txt"))
            fs::current_path(fs::weakly_canonical(root2));
        else if (fs::exists(root3 / "dataset") && fs::exists(root3 / "CMakeLists.txt"))
            fs::current_path(fs::weakly_canonical(root3));
    }
    catch (...)
    {
    }
}

int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);

    int bs = 8;
    if (argc >= 2) bs = std::max(1, std::atoi(argv[1]));
    chdirToProjectRoot(argc > 0 ? argv[0] : "");

    std::cout << "=== deepfar: тест GPU и сравнение СТАРОГО/НОВОГО обучения ===\n";
    std::cout << "CWD: " << fs::current_path().string() << "\n";
    std::cout << "batch_size = " << bs << "\n\n";

    // ---------------- [0] Окружение ----------------
    std::cout << "[0] Окружение\n";
    const bool cuda = torch::cuda::is_available();
    std::cout << "  torch::cuda::is_available(): " << (cuda ? "YES" : "NO") << "\n";
    if (!cuda)
    {
        std::cout << "\n  GPU НЕ ИСПОЛЬЗУЕТСЯ — это и есть причина. Проверьте:\n"
            "   1) CMake выбрал libtorch_cpu (устаревший кэш: LIBTORCH_ROOT задан с CACHE).\n"
            "      Сделайте Reset Cache and Reload; в логе должно быть\n"
            "      'Using CUDA build of LibTorch'.\n"
            "   2) MSVC выкинул torch_cuda.dll при линковке. Добавьте к exe:\n"
            "      target_link_options(<tgt> PRIVATE \"/INCLUDE:?warp_size@cuda@at@@YAHXZ\")\n"
            "   3) Драйвер NVIDIA / версия CUDA не подходит под libtorch_cu*.\n";
        return 1;
    }

    std::cout << "  устройств: " << torch::cuda::device_count()
        << ",  cuDNN: " << (torch::cuda::cudnn_is_available() ? "YES" : "NO (свёртки будут медленными!)")
        << "\n\n";

    at::globalContext().setBenchmarkCuDNN(true); // как в train.cpp
    torch::Device dev(torch::kCUDA);

    // ---------------- [1] Чистый шаг GPU ----------------
    std::cout << "[1] Чистое время GPU на шаг (синтетические данные, без диска и loss)\n";
    const double gpuStepMs = benchGpuCompute(dev, bs);
    std::cout << "\n";

    // ---------------- [2] Loss ----------------
    std::cout << "[2] Loss: старый против нового\n";
    const LossBenchResult lossRes = benchLossSection(dev, bs);
    std::cout << "\n";

    // ---------------- [3] Сквозной прогон ----------------
    std::cout << "[3] Сквозной прогон по реальному датасету\n";
    double oldMs = 0.0, newMs = 0.0, loadMs = 0.0;
    bool haveE2E = false;
    try
    {
        auto entries = loadTrainEntries("dataset/labels.json");
        const int nBatches = static_cast<int>(
            std::min<size_t>(20, entries.size() / static_cast<size_t>(bs)));
        if (nBatches < 4)
        {
            std::cout << "  слишком мало файлов в dataset/labels.json — пропускаю.\n\n";
        }
        else
        {
            std::vector<size_t> order(entries.size());
            std::iota(order.begin(), order.end(), size_t{0});
            std::mt19937 g(1);
            std::shuffle(order.begin(), order.end(), g);

            // Прогреваем кэш ОС: оба варианта читают файлы из памяти,
            // поэтому сравнение честное (в обучении со 2-й эпохи так и есть).
            const size_t need = static_cast<size_t>(nBatches) * bs;
            for (size_t i = 0; i < need; ++i)
                (void)loadWav8Ch("dataset/" + entries[order[i]].file);

            std::cout << "  батчей в замере: " << nBatches << " (по " << bs << " файлов)\n";

            loadMs = benchLoaderOnly(entries, order, bs, nBatches);

            // Прогрев (cuDNN, аллокатор), потом замер.
            (void)runPipelineOld(entries, order, dev, bs, 3);
            oldMs = runPipelineOld(entries, order, dev, bs, nBatches);
            (void)runPipelineNew(entries, order, dev, bs, 3);
            newMs = runPipelineNew(entries, order, dev, bs, nBatches);
            haveE2E = true;

            std::cout << std::fixed << std::setprecision(1);
            std::cout << "  чтение одного батча с диска (синхронно): " << std::setw(8) << loadMs << " ms\n";
            std::cout << "  СТАРЫЙ пайплайн, мс на батч:              " << std::setw(8) << oldMs << " ms\n";
            std::cout << "  НОВЫЙ пайплайн, мс на батч:               " << std::setw(8) << newMs << " ms"
                << "   (в " << (oldMs / std::max(1e-9, newMs)) << " раз быстрее)\n\n";
        }
    }
    catch (const std::exception& e)
    {
        std::cout << "  пропущено: " << e.what() << "\n\n";
    }

    // ---------------- Итог ----------------
    std::cout << "=== ИТОГ ===\n";
    std::cout << std::fixed << std::setprecision(1);
    std::cout << "  чистый шаг GPU:            " << gpuStepMs << " ms\n";
    std::cout << "  loss старый -> новый:      " << lossRes.oldMs << " -> " << lossRes.newMs << " ms\n";
    if (haveE2E)
    {
        const double busyOld = std::min(100.0, 100.0 * gpuStepMs / std::max(1e-9, oldMs));
        const double busyNew = std::min(100.0, 100.0 * gpuStepMs / std::max(1e-9, newMs));
        std::cout << "  батч старый -> новый:      " << oldMs << " -> " << newMs << " ms\n";
        std::cout << "  загрузка GPU (оценка):     СТАРЫЙ ~" << busyOld << "%   НОВЫЙ ~" << busyNew << "%\n";
        std::cout << "\n  Как читать: загрузка GPU = (чистый шаг GPU) / (время батча).\n"
            "  Если у СТАРОГО она низкая, GPU большую часть времени ждал CPU:\n"
            "  чтение файлов и сотни мелких операций loss. Если у НОВОГО выросла —\n"
            "  причина была именно в этом. Сверьте с nvidia-smi во время train.exe.\n";
        if (busyNew < 60.0)
            std::cout << "\n  Загрузка НОВОГО всё ещё ниже 60%: посмотрите, что больше —\n"
                "  'чтение батча' (диск/CPU) или 'loss' (Hungarian на CPU). Можно поднять batch_size.\n";
    }
    return 0;
}
