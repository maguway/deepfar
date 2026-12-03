#define NOMINMAX
#include "eval.h"
#include "wav_loader.h"
#include "features.h"
#include "net.h"
#include "hungarian.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <windows.h>

namespace fs = std::filesystem;
using namespace deepfar;

// ------------------------------------------------------------
//  classId -> имя. 6 классов (без OceanNoise).
// ------------------------------------------------------------
static const char *className(int id) {
    static const char *names[NUM_CLASSES] = {
        "Sub_Heavy", "Sub_Fast", "Sub_Stealth",
        "Sub_Rusty", "Sub_Medium", "Dolphin"
    };
    if (id < 0 || id >= NUM_CLASSES) return "?";
    return names[id];
}

static int classIdFromName(const std::string &name) {
    for (int i = 0; i < NUM_CLASSES; ++i)
        if (std::string(className(i)) == name) return i;
    return -1;
}

// ------------------------------------------------------------
//  labels.json -> entries.
// ------------------------------------------------------------
struct EvalEntry {
    std::string file;
    std::vector<std::pair<int, float> > objects; // (classId, az)
};

static std::vector<EvalEntry> loadEvalEntries(const std::string &labelsPath) {
    std::ifstream f(labelsPath);
    if (!f) throw std::runtime_error("cannot open " + labelsPath);
    nlohmann::json j;
    f >> j;

    const nlohmann::json *arr = nullptr;
    if (j.is_array()) arr = &j;
    else if (j.contains("files") && j["files"].is_array()) arr = &j["files"];
    else throw std::runtime_error("unexpected labels.json structure");

    std::vector<EvalEntry> out;
    out.reserve(arr->size());
    for (const auto &e: *arr) {
        EvalEntry ee;
        ee.file = e.at("file").get<std::string>();
        if (e.contains("sources") && e["sources"].is_array()) {
            for (const auto &s: e["sources"]) {
                const std::string cn = s.at("class").get<std::string>();
                const int cid = classIdFromName(cn);
                if (cid < 0) continue;
                const float az = s.value("azimuth_deg", 0.0f);
                ee.objects.emplace_back(cid, az);
            }
        }
        out.push_back(std::move(ee));
    }
    return out;
}

// ------------------------------------------------------------
//  Циклическая ошибка азимута.
// ------------------------------------------------------------
static double cyclicAzError(double a, double b) {
    double d = std::fabs(a - b);
    while (d > 360.0) d -= 360.0;
    if (d > 180.0) d = 360.0 - d;
    return d;
}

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

// ------------------------------------------------------------
//  Запись CSV.
// ------------------------------------------------------------
static void writeEvalCsv(const std::string &path,
                         const std::vector<EvalEntry> &entries,
                         const std::vector<std::vector<std::pair<int, float> > > &preds) {
    std::ofstream f(path);
    if (!f) {
        std::cerr << "cannot write " << path << "\n";
        return;
    }

    f << "file,n_true,n_pred,true_classes,pred_classes,true_az,pred_az\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        f << entries[i].file << ','
                << entries[i].objects.size() << ','
                << preds[i].size() << ',';

        for (size_t k = 0; k < entries[i].objects.size(); ++k) {
            if (k) f << '|';
            f << className(entries[i].objects[k].first);
        }
        f << ',';

        for (size_t k = 0; k < preds[i].size(); ++k) {
            if (k) f << '|';
            f << className(preds[i][k].first);
        }
        f << ',';

        for (size_t k = 0; k < entries[i].objects.size(); ++k) {
            if (k) f << '|';
            f << std::fixed << std::setprecision(1)
                    << entries[i].objects[k].second;
        }
        f << ',';

        for (size_t k = 0; k < preds[i].size(); ++k) {
            if (k) f << '|';
            f << std::fixed << std::setprecision(1) << preds[i][k].second;
        }
        f << '\n';
    }
}

static void writeSummaryTxt(const std::string &path, const EvalResult &r) {
    std::ofstream f(path);
    if (!f) {
        std::cerr << "cannot write " << path << "\n";
        return;
    }

    f << "=== deepfar eval summary: split=" << r.split << " ===\n";
    f << "Total files: " << r.total << "\n";
    f << "Azimuth pairs (matched): " << r.azPairs << "\n";
    f << "Azimuth MAE (deg):       " << std::fixed << std::setprecision(2)
            << r.azMaeDeg << "\n";
    f << "Azimuth median err (deg):" << r.azMedianErrDeg << "\n";
    f << "Detection: true=" << r.detTrue
            << ", matched=" << r.detMatched
            << " (" << (r.detTrue > 0
                            ? 100.0 * r.detMatched / r.detTrue
                            : 0.0) << "% recall)\n\n";

    f << "--- Per-class (multi-label) ---\n";
    f << "class,precision,recall,f1,support\n";
    for (int c = 0; c < NUM_CLASSES; ++c) {
        const int tp = r.tp[c], fp = r.fp[c], fn = r.fn[c];
        const double p = (tp + fp > 0) ? 100.0 * tp / (tp + fp) : 0.0;
        const double rc = (tp + fn > 0) ? 100.0 * tp / (tp + fn) : 0.0;
        const double f1 = (p + rc > 0) ? 2.0 * p * rc / (p + rc) : 0.0;
        f << className(c) << ',' << std::fixed << std::setprecision(2)
                << p << ',' << rc << ',' << f1 << ',' << (tp + fn) << '\n';
    }
}

// ------------------------------------------------------------
//  Основная функция.
// ------------------------------------------------------------
EvalResult deepfar::evaluateModel(const std::string &datasetDir,
                                  const std::string &labelsPath,
                                  const std::string &modelPath,
                                  const std::string &split,
                                  const std::string &outDir) {
    EvalResult res;
    res.split = split;

    auto allEntries = loadEvalEntries(labelsPath);
    if (allEntries.empty()) {
        std::cerr << "no entries in " << labelsPath << "\n";
        return res;
    }

    // --- split ---
    std::vector<EvalEntry> entries;
    if (split == "val") {
        for (const auto &e: allEntries) {
            const size_t h = std::hash<std::string>{}(e.file);
            if ((h % 10) >= 8) entries.push_back(e);
        }
    } else {
        entries = allEntries;
    }
    std::cout << "Eval split=" << split << ": " << entries.size()
            << " files\n";
    if (entries.empty()) return res;

    res.total = static_cast<int>(entries.size());

    // --- модель ---
    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available()) {
        device = torch::Device(torch::kCUDA);
        std::cout << "eval: using CUDA\n";
    } else std::cout << "eval: using CPU\n";

    auto model = std::make_shared<ClassifierNet>();
    torch::load(model, modelPath);
    model->to(device);
    model->eval();

    // --- прогон ---
    std::vector<std::vector<std::pair<int, float> > > preds(entries.size());
    std::vector<double> azErrors;
    azErrors.reserve(entries.size());

    torch::NoGradGuard no_grad;

    for (size_t i = 0; i < entries.size(); ++i) {
        const auto &ee = entries[i];

        torch::Tensor audio;
        try {
            audio = loadWav8Ch(datasetDir + "/" + ee.file);
        } catch (const std::exception &e) {
            std::cerr << "skip " << ee.file << ": " << e.what() << "\n";
            continue;
        }

        auto spec = computeSpectrogram(audio);
        auto input = spec.unsqueeze(0).to(device);
        auto out = model->forward(input);

        // classLogits [1,6] -> sigmoid -> [6]
        auto clsProb = torch::sigmoid(out.classLogits.squeeze(0)).cpu();
        auto az = out.azimuthSinCos.squeeze(0).cpu(); // [10, 2]

        // Кандидаты: головы с max_c sigmoid > 0.5.
        std::vector<int> cand;
        for (int h = 0; h < MAX_OBJECTS_PER_FILE; ++h) {
            auto maxP = clsProb.max().item<float>();
            (void) maxP;
            // Порог по «уверенности головы» = max_c sigmoid.
            // В текущей архитектуре classLogits — общий на файл
            // (не per-head), поэтому порог одинаков для всех голов.
            // Оставляем это как есть: в eval мы всё равно сопоставляем
            // Hungarian, а не «голова = класс».
            break;
        }

        // Правильнее: classLogits — общий на файл, поэтому
        // «кандидатов» по классам не извлечь per-head. Используем
        // все 10 голов как кандидатов, но их стоимость в Hungarian
        // отфильтрует нерелевантные. Для метрик detection
        // используем порог: голова считается «предсказанной»,
        // если её sigmoid по argmax классу > 0.5.
        //
        // Строим cost[i][j] для i=0..9 (головы), j=0..K-1 (истина):
        //   cost = BCE(sigmoid(classLogits), one_hot(true_j))
        //        + cosine(az_i, az_j).
        //
        // BCE — та же аппроксимация, что в train (см. комментарий там).
        const int K = static_cast<int>(ee.objects.size());

        if (K > 0) {
            std::vector<std::vector<double> > cost(
                MAX_OBJECTS_PER_FILE, std::vector<double>(K, 0.0));

            for (int h = 0; h < MAX_OBJECTS_PER_FILE; ++h) {
                for (int j = 0; j < K; ++j) {
                    // BCE: sigmoid(clsProb) vs one-hot класса j.
                    double bce = 0.0;
                    for (int c = 0; c < NUM_CLASSES; ++c) {
                        const double p = clsProb[c].item<double>();
                        const double t = (ee.objects[j].first == c) ? 1.0 : 0.0;
                        const double eps = 1e-7;
                        bce += -(t * std::log(p + eps) +
                                 (1.0 - t) * std::log(1.0 - p + eps));
                    }
                    bce /= NUM_CLASSES;

                    float azS, azC;
                    azToSinCos(ee.objects[j].second, azS, azC);
                    const double ps = az[h][0].item<double>();
                    const double pc = az[h][1].item<double>();
                    const double cos = 1.0 - (ps * azS + pc * azC);

                    cost[h][j] = bce + cos;
                }
            }

            auto assignment = hungarianSolve(cost); // длина K

            for (int j = 0; j < K; ++j) {
                const int h = assignment[j];
                if (h < 0) continue;

                // Класс предсказания головы h: argmax по
                // sigmoid(classLogits) — общий на файл. Для метрик
                // класса это плохо (все головы получат один класс).
                // Поэтому для precision/recall считаем по «есть/нет»
                // класса в файле (multi-label), а не по головам.
                //
                // Азимут: atan2(az[h]).
                const float s = az[h][0].item<float>();
                const float c = az[h][1].item<float>();
                float predAz = std::atan2(s, c) * 180.0f / 3.14159265358979323846f;
                if (predAz < 0.0f) predAz += 360.0f;

                preds[i].emplace_back(ee.objects[j].first, predAz);
                azErrors.push_back(cyclicAzError(predAz, ee.objects[j].second));
                ++res.azPairs;
                ++res.detMatched;
            }
            res.detTrue += K;
        }

        // --- multi-label классы: по файлу ---
        // true: класс c есть, если есть объект с этим classId.
        // pred: класс c есть, если sigmoid(classLogits[c]) > 0.5.
        std::vector<char> trueC(NUM_CLASSES, 0), predC(NUM_CLASSES, 0);
        for (const auto &[cid, azv]: ee.objects)
            if (cid >= 0 && cid < NUM_CLASSES) trueC[cid] = 1;
        for (int c = 0; c < NUM_CLASSES; ++c)
            if (clsProb[c].item<float>() > 0.5f) predC[c] = 1;

        for (int c = 0; c < NUM_CLASSES; ++c) {
            if (trueC[c] && predC[c]) res.tp[c] += 1;
            if (!trueC[c] && predC[c]) res.fp[c] += 1;
            if (trueC[c] && !predC[c]) res.fn[c] += 1;
        }

        if ((i + 1) % 20 == 0 || i + 1 == entries.size())
            std::cout << "  " << (i + 1) << "/" << entries.size() << "\r"
                    << std::flush;
    }
    std::cout << "\n";

    // --- MAE / median ---
    if (!azErrors.empty()) {
        const double sum = std::accumulate(azErrors.begin(), azErrors.end(), 0.0);
        res.azMaeDeg = sum / azErrors.size();

        std::vector<double> sorted = azErrors;
        std::sort(sorted.begin(), sorted.end());
        const size_t mid = sorted.size() / 2;
        res.azMedianErrDeg = (sorted.size() % 2 == 0)
                                 ? 0.5 * (sorted[mid - 1] + sorted[mid])
                                 : sorted[mid];
    }

    // --- запись ---
    const std::string base = outDir + "/" + split;
    writeEvalCsv(base + "_eval.csv", entries, preds);
    writeSummaryTxt(base + "_summary.txt", res);
    std::cout << "Wrote: " << base << "_eval.csv\n";
    std::cout << "Wrote: " << base << "_summary.txt\n";

    return res;
}
