#define NOMINMAX
#include "dataset.h"
#include "wav_loader.h"
#include "features.h"
#include "net.h"
#include "hungarian.h"
#include <iostream>
#include <windows.h>
#include <algorithm>
#include <random>
#include <cmath>
#include <filesystem>

using namespace deepfar;

// ============================================================
//  Утилиты.
// ============================================================

// Циклическая разница азимутов, градусы, [0, 180].
static float cyclicDiffDeg(float a, float b) {
    float d = std::fabs(a - b);
    while (d > 360.0f) d -= 360.0f;
    if (d > 180.0f) d = 360.0f - d;
    return d;
}

// Класс + азимут -> (sin, cos). az = -1 (нет объекта) -> (0, 0).
static void azToSinCos(float azDeg, float &s, float &c) {
    if (azDeg < 0.0f) {
        s = 0.0f;
        c = 0.0f;
        return;
    }
    const float r = azDeg * 3.14159265358979323846f / 180.0f;
    s = std::sin(r);
    c = std::cos(r);
}

// ============================================================
//  Один файл -> (inputs, trueClasses, trueAz).
//  trueClasses: one-hot по 6 классам, сумма может быть > 1
//  (multi-label, но в наших данных классы не повторяются).
//  trueAz: [MAX_OBJECTS_PER_FILE] — первые K валидны (>= 0),
//  остальные = -1 (нет объекта).
// ============================================================
struct TrainSample {
    torch::Tensor spec; // [8, F, T]
    torch::Tensor trueClasses; // [6] float
    std::vector<float> trueAz; // длина MAX_OBJECTS_PER_FILE, -1 = нет
    int numObjects = 0; // сколько реально объектов
};

static TrainSample loadOne(const std::string &path) {
    TrainSample s;
    auto audio = loadWav8Ch(path);
    s.spec = computeSpectrogram(audio);

    s.trueClasses = torch::zeros({NUM_CLASSES});
    s.trueAz.assign(MAX_OBJECTS_PER_FILE, -1.0f);

    // Метаданные читаем из labels.json через уже существующий loadLabels?
    // Нет — loadLabels в eval.h (Single). Для train нам нужны objects
    // напрямую. Поэтому train читает labels.json сам, один раз,
    // и передаёт сюда objects по индексу. См. main().
    return s;
}

// ============================================================
//  Заполнить trueClasses / trueAz из objects (classId, az).
// ============================================================
static void fillSampleFromObjects(
    TrainSample &s,
    const std::vector<std::pair<int, float> > &objects) {
    s.trueClasses.zero_();
    s.trueAz.assign(MAX_OBJECTS_PER_FILE, -1.0f);
    s.numObjects = static_cast<int>(objects.size());

    int k = 0;
    for (const auto &[cid, az]: objects) {
        if (cid >= 0 && cid < NUM_CLASSES)
            s.trueClasses[cid] = 1.0f;
        if (k < MAX_OBJECTS_PER_FILE)
            s.trueAz[k++] = az;
    }
}

// ============================================================
//  Hungarian loss для одного файла.
//
//  classLogits: [B, 6] (до сигмоиды), для одного файла B=1 -> [6].
//  azPred:      [B, 10, 2] (sin, cos), для одного файла -> [10, 2].
//  trueClasses: [6] float (0/1).
//  trueAz:      [10] float (-1 = нет объекта).
//
//  Идея:
//    cost[i][j] = BCE(class_pred_i, class_true_j) + cosine(az_pred_i, az_true_j)
//    где i — голова (0..9), j — истинный объект (0..K-1).
//    Hungarian -> assignment (K пар), loss = сумма cost по парам
//    + penalty за «лишние» головы (не назначенные, но с
//    уверенным предсказанием класса/азимута) — чтобы модель
//    не плодила лишние объекты.
//
//  BCE(class_pred_i, class_true_j): мы не знаем, какой класс
//  «у головы i», голова i — это просто i-й объект. Поэтому
//  cost = сумма по 6 классам BCE(logit_i[c], true_j[c]) — т.е.
//  сравнение ВСЕГО вектора предсказания класса головы i
//  с one-hot истинного объекта j. Это даёт 0, если голова i
//  предсказала ровно класс объекта j.
//
//  cosine(az_pred_i, az_true_j) = 1 - (sin_i*sin_j + cos_i*cos_j)
//  (0 = совпало, 2 = противоположно).
// ============================================================

static torch::Tensor hungarianLoss(
    const torch::Tensor &classLogits, // [6]
    const torch::Tensor &azPred, // [10, 2]
    const torch::Tensor &trueClasses, // [6]
    const std::vector<float> &trueAz) // [10]
{
    const int K = static_cast<int>(
        std::count_if(trueAz.begin(), trueAz.end(),
                      [](float a) { return a >= 0.0f; }));

    // Если объектов нет — loss = BCE по всем 6 классам с нулями
    // (модель должна выдать все ~0), без азимута.
    if (K == 0) {
        auto bce = torch::binary_cross_entropy_with_logits(
            classLogits, torch::zeros_like(classLogits),
            /*weight=*/torch::Tensor(),
            /*reduction=*/torch::Reduction::Mean);
        return bce;
    }

    // Собираем trueAz только для реальных объектов.
    std::vector<float> trueAzK;
    trueAzK.reserve(K);
    for (float a: trueAz)
        if (a >= 0.0f) trueAzK.push_back(a);

    // Матрица стоимостей [MAX_OBJECTS_PER_FILE x K].
    const int N = MAX_OBJECTS_PER_FILE;
    std::vector<std::vector<double> > cost(N, std::vector<double>(K, 0.0));

    // Предвычисляем BCE-компоненту: для каждого истинного объекта j
    // cost_class[i] = BCE(logits[i], one_hot_j).
    // BCE(logit, target) = -[t*log(sig) + (1-t)*log(1-sig)], усреднён по 6.
    // Считаем на CPU (K и N малы).
    auto logitsCpu = classLogits.detach().cpu();
    auto trueCpu = trueClasses.detach().cpu();
    auto azCpu = azPred.detach().cpu();

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < K; ++j) {
            // BCE по 6 классам: logit_i vs one_hot_j (мы берём
            // trueClasses, но для multi-label объекта j нужен
            // именно one-hot этого объекта. В наших данных классы
            // не повторяются, поэтому trueClasses уже one-hot
            // (сумма = K, каждый класс — один раз). Для объекта j
            // из общего вектора trueClasses не восстановить one-hot
            // без списка классов. Поэтому используем сам trueClasses
            // как target — это даёт «сколько классов в файле», а не
            // «какой класс у объекта j». Для одного объекта (K=1)
            // это корректно. Для K>1 — приближение.
            //
            // TODO (Фаза 4): передавать список classId для K
            // объектов, а не one-hot всего файла. Сейчас K <= 10,
            // но классы в файле не повторяются (5+1 = 6 макс).
            double bce = 0.0;
            for (int c = 0; c < NUM_CLASSES; ++c) {
                const double logit = logitsCpu[c].item<double>();
                const double t = trueCpu[c].item<double>();
                const double sig = 1.0 / (1.0 + std::exp(-logit));
                const double eps = 1e-7;
                bce += -(t * std::log(sig + eps) +
                         (1.0 - t) * std::log(1.0 - sig + eps));
            }
            bce /= NUM_CLASSES;

            // cosine: 1 - (sin_i*sin_j + cos_i*cos_j).
            float azS, azC;
            azToSinCos(trueAzK[j], azS, azC);
            const double ps = azCpu[i][0].item<double>();
            const double pc = azCpu[i][1].item<double>();
            const double cos = 1.0 - (ps * azS + pc * azC);

            cost[i][j] = bce + cos;
        }
    }

    auto assignment = hungarianSolve(cost); // длина K

    // Loss = сумма cost по назначенным парам.
    auto loss = torch::zeros({});
    for (int j = 0; j < K; ++j) {
        const int i = assignment[j];
        if (i < 0) continue;
        // Пересчитываем cost уже в Tensor (чтобы граф не порвался).
        // classLogits[i] vs one-hot? У нас нет one-hot j. Используем
        // ту же аппроксимацию: BCE(classLogits[i], trueClasses).
        auto bce = torch::binary_cross_entropy_with_logits(
            classLogits, trueClasses,
            /*weight=*/torch::Tensor(),
            /*reduction=*/torch::Reduction::Mean);

        // cos: через dot product azPred[i] и (sin, cos) истинного.
        float azS, azC;
        azToSinCos(trueAzK[j], azS, azC);
        auto azTrue = torch::tensor({azS, azC},
                                    torch::TensorOptions().dtype(torch::kFloat32));
        auto azPredI = azPred[i];
        auto cos = 1.0 - (azPredI * azTrue).sum();

        // Штраф за «уверенные» не назначенные головы — чтобы
        // модель не плодила объекты. Только для голов i,
        // не попавших в assignment, и только если sigmoid(classLogits)
        // высокая (модель «уверена», что объект есть).
        loss = loss + bce + cos;
    }

    // Penalty за лишние головы: для не назначенных i,
    // max_c sigmoid(logit_i[c]) * 0.1 — тянем к 0.
    std::vector<char> used(N, 0);
    for (int i: assignment) if (i >= 0) used[i] = 1;
    auto probs = torch::sigmoid(classLogits);
    for (int i = 0; i < N; ++i) {
        if (used[i]) continue;
        auto maxP = probs.max();
        loss = loss + 0.1 * maxP;
    }

    return loss / static_cast<float>(K);
}

// ============================================================
//  Мини-парсер labels.json для train: нам нужны objects[].
//  Формат: { "files": [ { "file": "...", "sources": [ {"class": "...", "azimuth_deg": N}, ... ] }, ... ] }
//  Класс -> classId по фиксированному списку (6 классов, без OceanNoise).
// ============================================================
#include <nlohmann/json.hpp>
#include <fstream>
#include <unordered_map>

static int trainClassIdFromName(const std::string &name) {
    static const std::vector<std::string> names = {
        "Sub_Heavy", "Sub_Fast", "Sub_Stealth", "Sub_Rusty",
        "Sub_Medium", "Dolphin"
    };
    for (int i = 0; i < static_cast<int>(names.size()); ++i)
        if (names[i] == name) return i;
    return -1;
}

struct TrainEntry {
    std::string file; // относительный путь от dataset/
    std::vector<std::pair<int, float> > objects; // (classId, az)
};

static std::vector<TrainEntry> loadTrainEntries(const std::string &labelsPath) {
    std::ifstream f(labelsPath);
    if (!f) throw std::runtime_error("cannot open " + labelsPath);
    nlohmann::json j;
    f >> j;

    const nlohmann::json *arr = nullptr;
    if (j.is_array()) arr = &j;
    else if (j.contains("files") && j["files"].is_array()) arr = &j["files"];
    else throw std::runtime_error("unexpected labels.json structure");

    std::vector<TrainEntry> out;
    out.reserve(arr->size());
    for (const auto &e: *arr) {
        TrainEntry te;
        te.file = e.at("file").get<std::string>();
        if (e.contains("sources") && e["sources"].is_array()) {
            for (const auto &s: e["sources"]) {
                const std::string cn = s.at("class").get<std::string>();
                const int cid = trainClassIdFromName(cn);
                if (cid < 0) continue; // OceanNoise и т.п.
                const float az = s.value("azimuth_deg", 0.0f);
                te.objects.emplace_back(cid, az);
            }
        }
        out.push_back(std::move(te));
    }
    return out;
}

// ============================================================
//  main
// ============================================================
int main() {
    SetConsoleOutputCP(CP_UTF8);

    // --- 1. Устройство ---
    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available()) {
        device = torch::Device(torch::kCUDA);
        std::cout << "CUDA is available! Training on GPU.\n";
    } else {
        std::cout << "Training on CPU. (This might take a while)\n";
    }

    // --- 2. Загрузка меток ---
    auto entries = loadTrainEntries("dataset/labels.json");
    std::cout << "Loaded " << entries.size() << " entries from labels.json\n";

    // --- 3. Сплит (стратифицированный по набору классов файла) ---
    // Простой детерминированный сплит: 80/20 по хешу filepath.
    // (Dataset::split() не используем — он Single и по одному классу;
    //  перепишем в Фазе 3 вместе с eval.cpp.)
    std::vector<size_t> trainIdx, valIdx;
    trainIdx.reserve(entries.size() * 8 / 10);
    valIdx.reserve(entries.size() * 2 / 10);
    for (size_t i = 0; i < entries.size(); ++i) {
        // hash(filepath) % 10 < 8 -> train, иначе val.
        const size_t h = std::hash<std::string>{}(entries[i].file);
        if ((h % 10) < 8) trainIdx.push_back(i);
        else valIdx.push_back(i);
    }
    std::cout << "Train: " << trainIdx.size()
            << ", Val: " << valIdx.size() << "\n";

    // --- 4. Модель ---
    auto model = std::make_shared<ClassifierNet>();
    model->to(device);

    // --- 5. Оптимизатор и планировщик ---
    torch::optim::Adam optimizer(model->parameters(),
                                 torch::optim::AdamOptions(1e-3));
    auto scheduler = torch::optim::StepLR(optimizer, 10, 0.5);

    // --- 6. Параметры ---
    const int epochs = 30;
    const int batch_size = 8;
    float best_val_loss = 1e18f;

    std::cout << "Starting training for " << epochs << " epochs...\n\n";

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        // ================= TRAIN =================
        model->train();
        float running_loss = 0.0f;
        int n_batches = 0;

        std::vector<size_t> shuffled = trainIdx;
        std::mt19937 g(epoch);
        std::shuffle(shuffled.begin(), shuffled.end(), g);

        for (size_t i = 0; i < shuffled.size(); i += batch_size) {
            const size_t end = std::min(i + batch_size, shuffled.size());

            std::vector<torch::Tensor> specs;
            std::vector<torch::Tensor> cls;
            std::vector<std::vector<float> > azs;
            specs.reserve(end - i);
            cls.reserve(end - i);
            azs.reserve(end - i);

            for (size_t j = i; j < end; ++j) {
                const auto &te = entries[shuffled[j]];
                auto audio = loadWav8Ch("dataset/" + te.file);
                auto spec = computeSpectrogram(audio);
                specs.push_back(spec);

                TrainSample ts;
                fillSampleFromObjects(ts, te.objects);
                cls.push_back(ts.trueClasses);
                azs.push_back(ts.trueAz);
            }

            auto inputs = torch::stack(specs).to(device);
            auto targetsCls = torch::stack(cls).to(device);

            optimizer.zero_grad();
            auto out = model->forward(inputs); // NetOutput

            // Loss считаем по одному файлу в батче, затем усредняем.
            torch::Tensor batchLoss = torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
            for (size_t b = 0; b < (end - i); ++b) {
                auto logitB = out.classLogits[b];
                auto azB = out.azimuthSinCos[b];
                batchLoss = batchLoss + hungarianLoss(
                                logitB, azB, targetsCls[b], azs[b]);
            }
            batchLoss = batchLoss / static_cast<float>(end - i);

            batchLoss.backward();
            optimizer.step();

            running_loss += batchLoss.item<float>();
            ++n_batches;

            if ((i / batch_size) % 5 == 0)
                std::cout << "  epoch " << epoch
                        << "  batch " << (i / batch_size + 1)
                        << "  loss " << batchLoss.item<float>() << "\r"
                        << std::flush;
        }

        const float avg_train = running_loss / std::max(1, n_batches);

        // ================= VAL =================
        model->eval();
        float val_loss = 0.0f;
        int val_batches = 0;

        torch::NoGradGuard no_grad;
        for (size_t i = 0; i < valIdx.size(); i += batch_size) {
            const size_t end = std::min(i + batch_size, valIdx.size());

            std::vector<torch::Tensor> specs;
            std::vector<torch::Tensor> cls;
            std::vector<std::vector<float> > azs;

            for (size_t j = i; j < end; ++j) {
                const auto &te = entries[valIdx[j]];
                auto audio = loadWav8Ch("dataset/" + te.file);
                auto spec = computeSpectrogram(audio);
                specs.push_back(spec);

                TrainSample ts;
                fillSampleFromObjects(ts, te.objects);
                cls.push_back(ts.trueClasses);
                azs.push_back(ts.trueAz);
            }

            auto inputs = torch::stack(specs).to(device);
            auto targetsCls = torch::stack(cls).to(device);

            auto out = model->forward(inputs);

            torch::Tensor batchLoss = torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
            for (size_t b = 0; b < (end - i); ++b) {
                batchLoss = batchLoss + hungarianLoss(
                                out.classLogits[b], out.azimuthSinCos[b],
                                targetsCls[b], azs[b]);
            }
            batchLoss = batchLoss / static_cast<float>(end - i);

            val_loss += batchLoss.item<float>();
            ++val_batches;
        }
        const float avg_val = val_loss / std::max(1, val_batches);

        scheduler.step();

        std::cout << "Epoch [" << epoch << "/" << epochs << "] "
                << "Train Loss: " << avg_train << " | "
                << "Val Loss: " << avg_val;

        if (avg_val < best_val_loss) {
            best_val_loss = avg_val;
            torch::save(model, "deepfar_model.pt");
            std::cout << "  [*] Saved best model (Val Loss: " << best_val_loss << ")";
        }
        std::cout << "\n";
    }

    std::cout << "\nTraining complete! Best Val Loss: " << best_val_loss << "\n";
    std::cout << "Model saved to: deepfar_model.pt\n";
    return 0;
}
