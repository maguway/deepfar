#define NOMINMAX
#include "train_utils.h" // loadTrainEntries, hungarianLossBatch, BatchPrefetcher
#include "features.h"
#include "net.h"
#include "hungarian.h"

#include <iostream>
#include <iomanip>
#include <windows.h>
#include <algorithm>
#include <random>
#include <cmath>
#include <filesystem>
#include <chrono>
#include <cstdio>
#include <memory>
#include <vector>

using namespace deepfar;

// ============================================================
//  Валидация: ОДИН проход по файлам — loss + recall + MAE +
//  confident heads. (Раньше файлы читались и считались дважды.)
// ============================================================
struct ValStats
{
    int trueObjs = 0;
    int matched = 0;
    double maeDeg = 0.0;
    int confidentHeads = 0;
    int assigned = 0; // объектов, которым назначена голова
    int argmaxOk = 0; // из них — голова с верным argmax-классом (шанс ~17%)
};

static float runValidation(
    const std::shared_ptr<ClassifierNet>& model,
    const std::vector<TrainEntry>& entries,
    const std::vector<size_t>& valIdx,
    torch::Device device,
    int batch_size,
    ValStats& st)
{
    torch::NoGradGuard no_grad;
    model->eval();

    st = ValStats{};
    double sumErr = 0.0;
    int nErr = 0;
    float lossSum = 0.0f;
    int nBatches = 0;

    BatchPrefetcher pf(entries, valIdx, batch_size, device.is_cuda());
    Batch batch;
    while (pf.next(batch))
    {
        auto audio = batch.audio.to(device, /*non_blocking=*/true);
        auto inputs = computeSpectrogram(audio);
        auto out = model->forward(inputs);

        auto loss = hungarianLossBatch(out.classLogits, out.azimuthSinCos, batch.objs);
        lossSum += loss.item<float>();
        ++nBatches;

        const auto& objs = batch.objs;
        const int B = static_cast<int>(objs.size());

        auto clsProb = torch::sigmoid(out.classLogits).detach().cpu().contiguous();
        auto az = out.azimuthSinCos.detach().cpu().contiguous();
        const float* cp = clsProb.data_ptr<float>(); // [B,10,6]
        const float* ap = az.data_ptr<float>(); // [B,10,2]

        for (int b = 0; b < B; ++b)
        {
            st.trueObjs += static_cast<int>(objs[b].size());

            for (int h = 0; h < MAX_OBJECTS_PER_FILE; ++h)
            {
                float mp = -1.0f;
                for (int c = 0; c < NUM_CLASSES; ++c)
                    mp = std::max(mp, cp[(b * MAX_OBJECTS_PER_FILE + h) * NUM_CLASSES + c]);
                if (mp > 0.5f) ++st.confidentHeads;
            }

            const int K = static_cast<int>(objs[b].size());
            if (K == 0) continue;

            std::vector<std::vector<double>> cm(
                MAX_OBJECTS_PER_FILE, std::vector<double>(K, 0.0));
            for (int h = 0; h < MAX_OBJECTS_PER_FILE; ++h)
                for (int j = 0; j < K; ++j)
                {
                    double bce = 0.0;
                    for (int c = 0; c < NUM_CLASSES; ++c)
                    {
                        const double p = cp[(b * MAX_OBJECTS_PER_FILE + h) * NUM_CLASSES + c];
                        const double t = (objs[b][j].first == c) ? 1.0 : 0.0;
                        const double eps = 1e-7;
                        bce += -(t * std::log(p + eps) + (1.0 - t) * std::log(1.0 - p + eps));
                    }
                    bce /= NUM_CLASSES;

                    float s, c;
                    azToSinCos(objs[b][j].second, s, c);
                    const double ps = ap[(b * MAX_OBJECTS_PER_FILE + h) * 2 + 0];
                    const double pc = ap[(b * MAX_OBJECTS_PER_FILE + h) * 2 + 1];
                    const double cs = (1.0 - (ps * s + pc * c)) * 0.5;
                    cm[h][j] = bce + 2.0 * cs; // тот же вес, что в loss
                }
            auto as = hungarianAssign(cm);
            for (int j = 0; j < K; ++j)
            {
                const int h = (j < static_cast<int>(as.size())) ? as[j] : -1;
                if (h < 0) continue;
                // Засчитываем объект, только если назначенная голова уверена (p > 0.5)
                // и угадала класс. Раньше «Recall» всегда был 100%: венгерский алгоритм
                // назначает голову каждому объекту независимо от качества предсказания.
                const float* hp = cp + (b * MAX_OBJECTS_PER_FILE + h) * NUM_CLASSES;
                int bestC = 0;
                for (int c = 1; c < NUM_CLASSES; ++c)
                    if (hp[c] > hp[bestC]) bestC = c;
                ++st.assigned;
                if (bestC == objs[b][j].first) ++st.argmaxOk;
                if (bestC != objs[b][j].first || hp[bestC] <= 0.5f) continue;
                ++st.matched;
                const float s = ap[(b * MAX_OBJECTS_PER_FILE + h) * 2 + 0];
                const float c = ap[(b * MAX_OBJECTS_PER_FILE + h) * 2 + 1];
                float pa = std::atan2(s, c) * 180.0f / 3.14159265358979323846f;
                if (pa < 0.0f) pa += 360.0f;
                double e = std::fabs(pa - objs[b][j].second);
                while (e > 360.0) e -= 360.0;
                if (e > 180.0) e = 360.0 - e;
                sumErr += e;
                ++nErr;
            }
        }
    }
    if (nErr > 0) st.maeDeg = sumErr / nErr;
    return lossSum / static_cast<float>(std::max(1, nBatches));
}

static int runTraining()
{
    SetConsoleOutputCP(CP_UTF8);

    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available())
    {
        device = torch::Device(torch::kCUDA);
        std::cout << "CUDA is available! Training on GPU.\n";
        std::cout << "CUDA devices: " << torch::cuda::device_count()
            << ", cuDNN: " << (torch::cuda::cudnn_is_available() ? "yes" : "NO (convs will be slow!)")
            << "\n";
        // Формы входа фиксированы -> cuDNN может подобрать самый быстрый алгоритм.
        at::globalContext().setBenchmarkCuDNN(true);
    }
    else
    {
        std::cout << "Training on CPU. (CUDA NOT available: проверьте сборку LibTorch и CMake-кэш)\n";
    }

    auto entries = loadTrainEntries("dataset/labels.json");
    std::cout << "Loaded " << entries.size() << " entries\n";

    // Сплит тот же, что в eval (по хешу filepath).
    std::vector<size_t> trainIdx, valIdx;
    trainIdx.reserve(entries.size() * 8 / 10);
    valIdx.reserve(entries.size() * 2 / 10);
    for (size_t i = 0; i < entries.size(); ++i)
    {
        const size_t h = std::hash<std::string>{}(entries[i].file);
        if ((h % 10) < 8) trainIdx.push_back(i);
        else valIdx.push_back(i);
    }
    std::cout << "Train: " << trainIdx.size()
        << ", Val: " << valIdx.size() << "\n";

    auto model = std::make_shared<ClassifierNet>();
    model->to(device);

    torch::optim::Adam optimizer(model->parameters(),
                                 torch::optim::AdamOptions(1e-3));
    auto scheduler = torch::optim::StepLR(optimizer, 10, 0.5);

    const int epochs = 30;
    const int batch_size = 8; // при запасе видеопамяти можно поднять до 16/32
    float best_val_loss = 1e18f;

    std::cout << "Starting training for " << epochs << " epochs...\n\n";

    for (int epoch = 1; epoch <= epochs; ++epoch)
    {
        const auto tEpoch0 = std::chrono::steady_clock::now();

        model->train();
        torch::Tensor runLoss = torch::zeros({}, device); // копим на GPU, без sync
        int n_batches = 0;
        const int totalBatches = static_cast<int>(
            (trainIdx.size() + static_cast<size_t>(batch_size) - 1) / static_cast<size_t>(batch_size));
        auto lastPrint = std::chrono::steady_clock::now();
        std::cout << "Epoch " << epoch << "/" << epochs << ": "
            << totalBatches << " батчей по " << batch_size << " файлов" << std::endl;

        std::vector<size_t> shuffled = trainIdx;
        std::mt19937 g(epoch);
        std::shuffle(shuffled.begin(), shuffled.end(), g);

        {
            BatchPrefetcher pf(entries, shuffled, batch_size, device.is_cuda());
            Batch batch;
            while (pf.next(batch))
            {
                auto audio = batch.audio.to(device, /*non_blocking=*/true);
                auto inputs = computeSpectrogram(audio);

                optimizer.zero_grad();
                auto out = model->forward(inputs);
                auto loss = hungarianLossBatch(
                    out.classLogits, out.azimuthSinCos, batch.objs);

                loss.backward();
                optimizer.step();

                runLoss += loss.detach();
                ++n_batches;

                // Прогресс: после 1-го батча, затем не реже раза в 10 с,
                // и на последнем батче. item() (sync с GPU) — только здесь.
                const auto now = std::chrono::steady_clock::now();
                const double sinceLast =
                    std::chrono::duration<double>(now - lastPrint).count();
                if (n_batches == 1 || n_batches == totalBatches || sinceLast >= 10.0)
                {
                    lastPrint = now;
                    const double elapsed =
                        std::chrono::duration<double>(now - tEpoch0).count();
                    const double perBatch = elapsed / n_batches;
                    const double eta = perBatch * (totalBatches - n_batches);
                    const float avgSoFar = runLoss.item<float>() / static_cast<float>(n_batches);
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                                  "  батч %d/%d | loss %.4f (средн. %.4f) | %.1f с/батч | "
                                  "прошло %.0f с | до конца эпохи ~%.0f с",
                                  n_batches, totalBatches, loss.item<float>(), avgSoFar,
                                  perBatch, elapsed, eta);
                    std::cout << buf << std::endl;
                }
            }
        }

        const float avg_train = runLoss.item<float>() / std::max(1, n_batches);

        std::cout << "  validation: " << valIdx.size() << " файлов..." << std::endl;
        ValStats vs;
        const float avg_val = runValidation(model, entries, valIdx, device, batch_size, vs);

        const double recall = (vs.trueObjs > 0)
                                  ? 100.0 * vs.matched / vs.trueObjs
                                  : 0.0;
        const double avgConf = valIdx.empty()
                                   ? 0.0
                                   : double(vs.confidentHeads) / valIdx.size();
        const double clsAcc = (vs.assigned > 0)
                                  ? 100.0 * vs.argmaxOk / vs.assigned
                                  : 0.0;

        scheduler.step();

        const double secs = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tEpoch0).count();

        std::cout.unsetf(std::ios::floatfield);
        std::cout << std::setprecision(6);
        std::cout << "Epoch [" << epoch << "/" << epochs << "] "
            << "Train Loss: " << avg_train << " | "
            << "Val Loss: " << avg_val << " | "
            << "Recall: " << std::fixed << std::setprecision(1) << recall
            << "% | AzMAE: " << std::fixed << std::setprecision(1)
            << vs.maeDeg << " deg | ConfHeads/file: "
            << std::fixed << std::setprecision(2) << avgConf
            << " | ClsAcc: " << std::setprecision(1) << clsAcc << "%"
            << " | " << std::setprecision(1) << secs << " s"
            << " | осталось ~" << std::setprecision(0)
            << secs * (epochs - epoch) / 60.0 << " мин";

        if (avg_val < best_val_loss)
        {
            best_val_loss = avg_val;
            torch::save(model, "deepfar_model.pt");
            std::cout << "  [*] Saved best model";
        }
        std::cout << "\n";
    }

    std::cout.unsetf(std::ios::floatfield);
    std::cout << std::setprecision(6);
    std::cout << "\nTraining complete! Best Val Loss: " << best_val_loss << "\n";
    std::cout << "Model saved to: deepfar_model.pt\n";
    return 0;
}

// ============================================================
//  Диагностика:  train.exe --probe [B]
//  Прогоняет ОДИН маленький батч (B файлов, по умолчанию 1) по этапам
//  и печатает время каждого. Название этапа печатается ДО его запуска
//  (с flush) — если процесс встанет, будет видно, на каком этапе.
// ============================================================
static int runProbe(int B)
{
    using Clock = std::chrono::steady_clock;
    SetConsoleOutputCP(CP_UTF8);
    g_lossDebug = true; // внутренние шаги loss будут печататься

    auto ms = [](Clock::time_point t0)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    std::cout << "=== PROBE: один батч из " << B << " файл(ов), по этапам ===\n";
    std::cout << at::get_parallel_info() << std::endl; // потоки, OpenMP, MKL, MKLDNN

    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available()) device = torch::Device(torch::kCUDA);
    std::cout << "device: " << (device.is_cuda() ? "CUDA" : "CPU") << std::endl;
    auto sync = [&]() { if (device.is_cuda()) torch::cuda::synchronize(); };

    auto entries = loadTrainEntries("dataset/labels.json");
    if (static_cast<int>(entries.size()) < B)
    {
        std::cout << "в датасете меньше " << B << " файлов\n";
        return 1;
    }

    auto model = std::make_shared<ClassifierNet>();
    model->to(device);
    model->train();

    std::cout << "[1] загрузка WAV..." << std::endl;
    auto t0 = Clock::now();
    std::vector<torch::Tensor> wavs;
    std::vector<ObjList> objs;
    for (int k = 0; k < B; ++k)
    {
        wavs.push_back(loadWav8Ch("dataset/" + entries[k].file));
        objs.push_back(entries[k].objects);
    }
    auto audio = torch::stack(wavs).to(device);
    sync();
    std::cout << "    готово: " << ms(t0) << " ms, форма " << audio.sizes() << std::endl;

    std::cout << "[2] спектрограмма..." << std::endl;
    t0 = Clock::now();
    auto inputs = computeSpectrogram(audio);
    sync();
    std::cout << "    готово: " << ms(t0) << " ms, форма " << inputs.sizes() << std::endl;

    std::cout << "[3] forward..." << std::endl;
    t0 = Clock::now();
    auto out = model->forward(inputs);
    sync();
    std::cout << "    готово: " << ms(t0) << " ms" << std::endl;

    std::cout << "    объектов в файле(ах): ";
    for (const auto& o : objs) std::cout << o.size() << " ";
    std::cout << "| выходы сети конечные: классы "
        << (torch::isfinite(out.classLogits).all().item<bool>() ? "да" : "НЕТ (NaN/Inf!)")
        << ", азимут "
        << (torch::isfinite(out.azimuthSinCos).all().item<bool>() ? "да" : "НЕТ (NaN/Inf!)")
        << std::endl;

    std::cout << "[4] loss..." << std::endl;
    t0 = Clock::now();
    auto loss = hungarianLossBatch(out.classLogits, out.azimuthSinCos, objs);
    sync();
    std::cout << "    готово: " << ms(t0) << " ms, loss = " << loss.item<float>() << std::endl;

    std::cout << "[5] backward..." << std::endl;
    t0 = Clock::now();
    loss.backward();
    sync();
    std::cout << "    готово: " << ms(t0) << " ms" << std::endl;

    std::cout << "=== PROBE завершён без зависаний ===" << std::endl;
    return 0;
}

int main(int argc, char** argv)
{
    namespace fs = std::filesystem;
    try
    {
        const fs::path exeDir = fs::absolute(argv[0]).parent_path();
        const fs::path root2 = exeDir / ".." / "..";
        const fs::path root3 = exeDir / ".." / ".." / "..";
        if (fs::exists(root2 / "dataset") && fs::exists(root2 / "CMakeLists.txt"))
            fs::current_path(fs::weakly_canonical(root2));
        else if (fs::exists(root3 / "dataset") && fs::exists(root3 / "CMakeLists.txt"))
            fs::current_path(fs::weakly_canonical(root3));
        else
            std::cerr << "warning: project root not found\n";
        std::cout << "CWD: " << fs::current_path().string() << "\n";
        if (argc >= 2 && std::string(argv[1]) == "--probe")
            return runProbe(argc >= 3 ? std::max(1, std::stoi(argv[2])) : 1);
        return runTraining();
    }
    catch (const std::exception& e)
    {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
    catch (...)
    {
        std::cerr << "FATAL: unknown exception\n";
        return 1;
    }
}
