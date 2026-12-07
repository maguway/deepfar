#define NOMINMAX
#include "wav_loader.h"
#include "features.h"
#include "net.h"
#include "hungarian.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <fstream>
#include <windows.h>
#include <algorithm>
#include <random>
#include <cmath>
#include <unordered_map>
#include <stdexcept>
#include <set>
#include <filesystem>

using namespace deepfar;

static void azToSinCos(float azDeg, float& s, float& c)
{
    if (azDeg < 0.0f)
    {
        s = 0.0f;
        c = 0.0f;
        return;
    }
    const float r = azDeg * 3.14159265358979323846f / 180.0f;
    s = std::sin(r);
    c = std::cos(r);
}

static int trainClassIdFromName(const std::string& name)
{
    static const std::vector<std::string> names = {
        "Sub_Heavy", "Sub_Fast", "Sub_Stealth", "Sub_Rusty",
        "Sub_Medium", "Dolphin"
    };
    for (int i = 0; i < static_cast<int>(names.size()); ++i)
        if (names[i] == name) return i;
    return -1;
}

struct TrainEntry
{
    std::string file;
    std::vector<std::pair<int, float>> objects;
};

static std::vector<TrainEntry> loadTrainEntries(const std::string& labelsPath)
{
    std::ifstream f(labelsPath);
    if (!f) throw std::runtime_error("cannot open " + labelsPath);
    nlohmann::json j;
    f >> j;
    const nlohmann::json* arr = nullptr;
    if (j.is_array()) arr = &j;
    else if (j.contains("files") && j["files"].is_array()) arr = &j["files"];
    else throw std::runtime_error("unexpected labels.json structure");
    std::vector<TrainEntry> out;
    out.reserve(arr->size());
    for (const auto& e : *arr)
    {
        TrainEntry te;
        te.file = e.at("file").get<std::string>();
        if (e.contains("sources") && e["sources"].is_array())
        {
            for (const auto& s : e["sources"])
            {
                const std::string cn = s.at("class").get<std::string>();
                const int cid = trainClassIdFromName(cn);
                if (cid < 0) continue;
                const float az = s.value("azimuth_deg", 0.0f);
                te.objects.emplace_back(cid, az);
            }
        }
        out.push_back(std::move(te));
    }
    return out;
}

// ============================================================
//  Батчевый Hungarian loss: cost на GPU, один .cpu() на батч.
//
//  classLogits: [B, 10, 6]  (до сигмоиды)
//  azPred:      [B, 10, 2]  (sin, cos)
//  objects:     [B] — списки (classId, az), длина K_b <= 10
//
//  cost[b][i][j] = BCE(sigmoid(logits[b,i]), one_hot(class_j))
//                 + (1 - dot(azPred[b,i], az_j)) / 2
//
//  Возвращает скаляр (среднее по батчу).
// ============================================================
static torch::Tensor hungarianLossBatch(
    const torch::Tensor& classLogits, // [B,10,6]
    const torch::Tensor& azPred, // [B,10,2]
    const std::vector<std::vector<std::pair<int, float>>>& objects)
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
            /*weight=*/torch::Tensor(),
            /*pos_weight=*/torch::Tensor(),
            /*reduction=*/torch::Reduction::Mean);
    }

    auto dev = classLogits.device();
    auto optsF = torch::TensorOptions().dtype(torch::kFloat32).device(dev);

    // one-hot targets [B, maxK, C] и azTrue [B, maxK, 2] на GPU.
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

    // BCE per (b,i,j): sigmoid(logits[b,i,:]) vs targets[b,j,:].
    // logits: [B,10,6] -> [B,10,1,6]; targets: [B,maxK,6] -> [B,1,maxK,6].
    auto logitsE = classLogits.unsqueeze(2); // [B,10,1,6]
    auto tgtE = targets.unsqueeze(1); // [B,1,maxK,6]
    auto bce4 = torch::binary_cross_entropy_with_logits(
        logitsE.expand({B, N, maxK, C}),
        tgtE.expand({B, N, maxK, C}),
        /*weight=*/torch::Tensor(),
        /*pos_weight=*/torch::Tensor(),
        /*reduction=*/torch::Reduction::None); // [B,10,maxK,6]
    auto bce = bce4.mean(-1); // [B,10,maxK]

    // cosine: 1 - dot(azPred[b,i], azTrue[b,j]); azPred [B,10,2], azTrue [B,maxK,2].
    auto dot = torch::matmul(azPred, azTrue.transpose(1, 2)); // [B,10,maxK]
    auto cosDist = (1.0 - dot) * 0.5;

    auto cost = bce + cosDist; // [B,10,maxK]

    // Один .cpu() на батч.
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
        assigns[b] = hungarianSolve(cm);
    }

    // Loss: BCE по назначенным парам + cosine + penalty.
    auto loss = torch::zeros({}, optsF);
    auto probs = torch::sigmoid(classLogits); // [B,10,6]

    for (int b = 0; b < B; ++b)
    {
        const int K = Ks[b];
        if (K == 0)
        {
            auto tgt0 = torch::zeros({N, C}, optsF);
            loss = loss + torch::binary_cross_entropy_with_logits(
                classLogits[b], tgt0,
                /*weight=*/torch::Tensor(),
                /*pos_weight=*/torch::Tensor(),
                /*reduction=*/torch::Reduction::Mean);
            continue;
        }

        std::vector<char> used(N, 0);
        for (int j = 0; j < K; ++j)
        {
            const int i = assigns[b][j];
            if (i < 0) continue;
            used[i] = 1;

            auto bceTerm = torch::binary_cross_entropy_with_logits(
                classLogits[b][i], targets[b][j],
                /*weight=*/torch::Tensor(),
                /*pos_weight=*/torch::Tensor(),
                /*reduction=*/torch::Reduction::Mean);
            auto cosTerm = (1.0 - (azPred[b][i] * azTrue[b][j]).sum()) * 0.5;
            loss = loss + bceTerm + cosTerm;
        }
        for (int i = 0; i < N; ++i)
        {
            if (used[i]) continue;
            loss = loss + 0.1 * probs[b][i].max();
        }
        loss = loss / static_cast<float>(K);
    }

    return loss / static_cast<float>(B);
}

// ============================================================
//  Быстрая диагностика на val: recall + MAE + confident heads.
// ============================================================
struct ValStats
{
    int trueObjs = 0;
    int matched = 0;
    double maeDeg = 0.0;
    int confidentHeads = 0;
};

static ValStats computeValStats(
    const std::shared_ptr<ClassifierNet>& model,
    const std::vector<TrainEntry>& entries,
    const std::vector<size_t>& valIdx,
    torch::Device device,
    int batch_size)
{
    ValStats st;
    double sumErr = 0.0;
    int nErr = 0;
    torch::NoGradGuard no_grad;

    for (size_t i0 = 0; i0 < valIdx.size(); i0 += batch_size)
    {
        const size_t end = std::min(i0 + batch_size, valIdx.size());
        const int B = static_cast<int>(end - i0);

        std::vector<torch::Tensor> specs;
        std::vector<std::vector<std::pair<int, float>>> objs;
        specs.reserve(B);
        objs.reserve(B);
        for (size_t v = i0; v < end; ++v)
        {
            const auto& te = entries[valIdx[v]];
            specs.push_back(loadWav8Ch("dataset/" + te.file));
            objs.push_back(te.objects);
        }

        auto audio = torch::stack(specs).to(device);
        auto inputs = computeSpectrogram(audio);
        auto out = model->forward(inputs);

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
                    cm[h][j] = bce + cs;
                }
            auto as = hungarianSolve(cm);
            for (int j = 0; j < K; ++j)
            {
                const int h = (j < (int)as.size()) ? as[j] : -1;
                if (h < 0) continue;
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
    return st;
}

static int runTraining()
{
    SetConsoleOutputCP(CP_UTF8);

    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available())
    {
        device = torch::Device(torch::kCUDA);
        std::cout << "CUDA is available! Training on GPU.\n";
    }
    else std::cout << "Training on CPU. (This might take a while)\n";

    auto entries = loadTrainEntries("dataset/labels.json");
    std::cout << "Loaded " << entries.size() << " entries\n";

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
    const int batch_size = 8;
    float best_val_loss = 1e18f;

    std::cout << "Starting training for " << epochs << " epochs...\n\n";

    for (int epoch = 1; epoch <= epochs; ++epoch)
    {
        model->train();
        float running_loss = 0.0f;
        int n_batches = 0;

        std::vector<size_t> shuffled = trainIdx;
        std::mt19937 g(epoch);
        std::shuffle(shuffled.begin(), shuffled.end(), g);

        for (size_t i = 0; i < shuffled.size(); i += batch_size)
        {
            const size_t end = std::min(i + batch_size, shuffled.size());

            std::vector<torch::Tensor> specs;
            std::vector<std::vector<std::pair<int, float>>> batchObjs;
            specs.reserve(end - i);
            batchObjs.reserve(end - i);

            for (size_t j = i; j < end; ++j)
            {
                const auto& te = entries[shuffled[j]];
                specs.push_back(loadWav8Ch("dataset/" + te.file));
                batchObjs.push_back(te.objects);
            }

            auto audio = torch::stack(specs).to(device);
            auto inputs = computeSpectrogram(audio);
            optimizer.zero_grad();
            auto out = model->forward(inputs);

            auto loss = hungarianLossBatch(
                out.classLogits, out.azimuthSinCos, batchObjs);

            loss.backward();
            optimizer.step();

            running_loss += loss.item<float>();
            ++n_batches;

            if ((i / batch_size) % 5 == 0)
                std::cout << "  epoch " << epoch
                    << "  batch " << (i / batch_size + 1)
                    << "  loss " << loss.item<float>() << "\r"
                    << std::flush;
        }

        const float avg_train = running_loss / std::max(1, n_batches);

        model->eval();
        float val_loss = 0.0f;
        int val_batches = 0;

        torch::NoGradGuard no_grad;
        for (size_t i = 0; i < valIdx.size(); i += batch_size)
        {
            const size_t end = std::min(i + batch_size, valIdx.size());
            std::vector<torch::Tensor> specs;
            std::vector<std::vector<std::pair<int, float>>> batchObjs;
            for (size_t j = i; j < end; ++j)
            {
                const auto& te = entries[valIdx[j]];
                specs.push_back(loadWav8Ch("dataset/" + te.file));
                batchObjs.push_back(te.objects);
            }
            auto audio = torch::stack(specs).to(device);
            auto inputs = computeSpectrogram(audio);
            auto out = model->forward(inputs);
            auto loss = hungarianLossBatch(
                out.classLogits, out.azimuthSinCos, batchObjs);
            val_loss += loss.item<float>();
            ++val_batches;
        }
        const float avg_val = val_loss / std::max(1, val_batches);

        ValStats vs = computeValStats(model, entries, valIdx, device, batch_size);
        const double recall = (vs.trueObjs > 0)
                                  ? 100.0 * vs.matched / vs.trueObjs
                                  : 0.0;
        const double avgConf = valIdx.empty()
                                   ? 0.0
                                   : double(vs.confidentHeads) / valIdx.size();

        scheduler.step();

        std::cout << "Epoch [" << epoch << "/" << epochs << "] "
            << "Train Loss: " << avg_train << " | "
            << "Val Loss: " << avg_val << " | "
            << "Recall: " << std::fixed << std::setprecision(1) << recall
            << "% | AzMAE: " << std::fixed << std::setprecision(1)
            << vs.maeDeg << " deg | ConfHeads/file: "
            << std::fixed << std::setprecision(2) << avgConf;

        if (avg_val < best_val_loss)
        {
            best_val_loss = avg_val;
            torch::save(model, "deepfar_model.pt");
            std::cout << "  [*] Saved best model";
        }
        std::cout << "\n";
    }

    std::cout << "\nTraining complete! Best Val Loss: " << best_val_loss << "\n";
    std::cout << "Model saved to: deepfar_model.pt\n";
    return 0;
}

int main(int argc, char** argv)
{
    namespace fs = std::filesystem;
    (void)argc;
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
