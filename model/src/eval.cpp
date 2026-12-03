#define NOMINMAX
#include "eval.h"
#include "dataset.h"
#include "wav_loader.h"
#include "features.h"
#include "net.h"
#include "doa.h"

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
//  Соответствие имя_класса -> classId (порядок как в Dataset).
// ------------------------------------------------------------
static int classIdFromName(const std::string &name) {
    static const std::vector<std::string> names = {
        "Sub_Heavy", "Sub_Fast", "Sub_Stealth", "Sub_Rusty",
        "Sub_Medium", "Dolphin", "OceanNoise"
    };
    for (int i = 0; i < static_cast<int>(names.size()); ++i)
        if (names[i] == name) return i;
    return -1;
}

// ------------------------------------------------------------
//  Нормализация пути:
//    '\' -> '/', убрать ведущий "dataset/".
//  labels.json и Dataset используют разные разделители/префиксы:
//    labels.json:  "Dolphin/0066.wav"          (прямые слэши, без префикса)
//    Dataset:      "dataset\Dolphin\0066.wav"  (обратные слэши, с префиксом)
// ------------------------------------------------------------
static std::string normalizePath(std::string s) {
    std::replace(s.begin(), s.end(), '\\', '/');
    const std::string prefix = "dataset/";
    if (s.rfind(prefix, 0) == 0)
        s = s.substr(prefix.size());
    return s;
}

// ------------------------------------------------------------
//  Парсер dataset/labels.json (формат 2.0).
//
//  Пример записи:
//    { "file": "Sub_Heavy/0001.wav", "class": "Sub_Heavy",
//      "receiver_snr_db": 30.0,
//      "sources": [{ "class": "Sub_Heavy", "azimuth_deg": 0.0 }] }
//
//  OceanNoise: "sources": []  -> azimuthDeg = -1.
// ------------------------------------------------------------
std::vector<LabelEntry> deepfar::loadLabels(const std::string &labelsPath) {
    std::ifstream f(labelsPath);
    if (!f)
        throw std::runtime_error("loadLabels: cannot open " + labelsPath);

    nlohmann::json j;
    f >> j;

    // Ожидаем либо массив записей, либо объект с полем "files" (массив).
    // Формат 2.0 — массив записей в корне. На всякий случай поддержим оба.
    const nlohmann::json *arr = nullptr;
    if (j.is_array())
        arr = &j;
    else if (j.contains("files") && j["files"].is_array())
        arr = &j["files"];
    else
        throw std::runtime_error("loadLabels: unexpected JSON structure");

    std::vector<LabelEntry> out;
    out.reserve(arr->size());

    for (const auto &e: *arr) {
        LabelEntry le;
        le.file = e.at("file").get<std::string>();
        le.className = e.at("class").get<std::string>();
        le.classId = classIdFromName(le.className);

        if (e.contains("sources") && e["sources"].is_array()
            && !e["sources"].empty()) {
            const auto &s0 = e["sources"][0];
            if (s0.contains("azimuth_deg"))
                le.azimuthDeg = s0["azimuth_deg"].get<float>();
        } else {
            le.azimuthDeg = -1.0f; // OceanNoise
        }

        out.push_back(std::move(le));
    }

    std::cout << "loadLabels: " << out.size() << " entries from "
            << labelsPath << "\n";
    return out;
}

// ------------------------------------------------------------
//  Циклическая ошибка азимута: min(|d|, 360-|d|).
// ------------------------------------------------------------
static double cyclicAzError(double a, double b) {
    double d = std::fabs(a - b);
    while (d > 360.0) d -= 360.0;
    if (d > 180.0) d = 360.0 - d;
    return d;
}

// ------------------------------------------------------------
//  Запись CSV: построчные результаты.
// ------------------------------------------------------------
static void writeEvalCsv(const std::string &path,
                         const std::vector<LabelEntry> &labels,
                         const std::vector<int> &predClass,
                         const std::vector<float> &conf,
                         const std::vector<float> &predAz,
                         const std::vector<float> &trueAz) {
    std::ofstream f(path);
    if (!f) {
        std::cerr << "writeEvalCsv: cannot open " << path << "\n";
        return;
    }

    f << "file,true_class,pred_class,confidence,true_az,pred_az_srp,az_err\n";
    for (size_t i = 0; i < labels.size(); ++i) {
        const auto &le = labels[i];
        f << le.file << ','
                << le.className << ','
                << predClass[i] << ','
                << std::fixed << std::setprecision(4) << conf[i] << ',';

        if (trueAz[i] >= 0.0f && predAz[i] >= 0.0f) {
            const double err = cyclicAzError(trueAz[i], predAz[i]);
            f << std::fixed << std::setprecision(2)
                    << trueAz[i] << ','
                    << predAz[i] << ','
                    << err;
        } else {
            f << ",,"; // нет азимута (OceanNoise)
        }
        f << '\n';
    }
}

// ------------------------------------------------------------
//  Запись confusion matrix 7x7.
// ------------------------------------------------------------
static void writeConfusionCsv(const std::string &path,
                              const int confusion[7][7]) {
    static const std::vector<std::string> names = {
        "Sub_Heavy", "Sub_Fast", "Sub_Stealth", "Sub_Rusty",
        "Sub_Medium", "Dolphin", "OceanNoise"
    };

    std::ofstream f(path);
    if (!f) {
        std::cerr << "writeConfusionCsv: cannot open " << path << "\n";
        return;
    }

    f << "true\\pred";
    for (const auto &n: names) f << ',' << n;
    f << '\n';

    for (int i = 0; i < 7; ++i) {
        f << names[i];
        for (int j = 0; j < 7; ++j)
            f << ',' << confusion[i][j];
        f << '\n';
    }
}

// ------------------------------------------------------------
//  Сводка в TXT: accuracy, MAE, per-class precision/recall.
// ------------------------------------------------------------
static void writeSummaryTxt(const std::string &path,
                            const EvalResult &r) {
    static const std::vector<std::string> names = {
        "Sub_Heavy", "Sub_Fast", "Sub_Stealth", "Sub_Rusty",
        "Sub_Medium", "Dolphin", "OceanNoise"
    };

    std::ofstream f(path);
    if (!f) {
        std::cerr << "writeSummaryTxt: cannot open " << path << "\n";
        return;
    }

    f << "=== deepfar eval summary: split=" << r.split << " ===\n";
    f << "Total files:   " << r.total << "\n";
    f << "Class correct: " << r.classCorrect << " / " << r.total
            << " (" << std::fixed << std::setprecision(2)
            << (r.classAccuracy * 100.0) << "%)\n";
    f << "\n--- Per-class ---\n";
    f << "class,precision,recall,support\n";

    for (int i = 0; i < 7; ++i) {
        int tp = r.confusion[i][i];
        int support = 0;
        int predTotal = 0;
        for (int j = 0; j < 7; ++j) {
            support += r.confusion[i][j];
            predTotal += r.confusion[j][i];
        }
        const double precision = (predTotal > 0)
                                     ? (100.0 * tp / predTotal)
                                     : 0.0;
        const double recall = (support > 0)
                                  ? (100.0 * tp / support)
                                  : 0.0;

        f << names[i] << ','
                << std::fixed << std::setprecision(2)
                << precision << ',' << recall << ',' << support << '\n';
    }

    f << "\n--- Azimuth (SRP-PHAT) ---\n";
    f << "Files with azimuth: " << r.azTotal << "\n";
    f << "MAE (deg):          " << std::fixed << std::setprecision(2)
            << r.azMaeDeg << "\n";
    f << "Median err (deg):   " << r.azMedianErrDeg << "\n";
}

// ------------------------------------------------------------
//  Основная функция.
// ------------------------------------------------------------
EvalResult deepfar::evaluateModel(const std::string &datasetDir,
                                  const std::string &labelsPath,
                                  const std::string &modelPath,
                                  const std::string &split,
                                  const std::string &splitPath,
                                  const std::string &outDir) {
    EvalResult res;
    res.split = split;

    // 1. Ground truth.
    const auto allLabels = loadLabels(labelsPath);

    // 2. Сплит: для "val" — только val-индексы, иначе все.
    std::vector<size_t> indices(allLabels.size());
    std::iota(indices.begin(), indices.end(), 0);

    if (split == "val") {
        Dataset ds(datasetDir); // сканирует папки, сортирует
        auto [trainIdx, valIdx] = ds.split(splitPath);

        // Dataset и labels.json могут быть упорядочены по-разному,
        // и используют разные разделители путей. normalizePath
        // приводит оба к каноническому виду.
        std::unordered_map<std::string, size_t> fileToLabel;
        for (size_t i = 0; i < allLabels.size(); ++i)
            fileToLabel[normalizePath(allLabels[i].file)] = i;

        std::vector<size_t> valLabels;
        valLabels.reserve(valIdx.size());
        for (size_t di: valIdx) {
            const std::string rel = normalizePath(ds.get(di).filepath);
            auto it = fileToLabel.find(rel);
            if (it != fileToLabel.end())
                valLabels.push_back(it->second);
            else
                std::cerr << "warning: label not found for " << rel << "\n";
        }
        indices = std::move(valLabels);
        std::cout << "Eval split=val: " << indices.size() << " files\n";
    } else {
        std::cout << "Eval split=all: " << indices.size() << " files\n";
    }

    if (indices.empty()) {
        std::cerr << "evaluateModel: no files to evaluate\n";
        return res;
    }

    // 3. Модель.
    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available()) {
        device = torch::Device(torch::kCUDA);
        std::cout << "eval: using CUDA\n";
    } else {
        std::cout << "eval: using CPU\n";
    }

    auto model = std::make_shared<ClassifierNet>();
    try {
        torch::load(model, modelPath);
    } catch (const std::exception &e) {
        throw std::runtime_error(
            std::string("evaluateModel: cannot load ") + modelPath
            + ": " + e.what());
    }
    model->to(device);
    model->eval();

    // 4. Прогон.
    std::vector<int> predClass(indices.size(), -1);
    std::vector<float> conf(indices.size(), 0.0f);
    std::vector<float> predAz(indices.size(), -1.0f);
    std::vector<float> trueAz(indices.size(), -1.0f);
    std::vector<LabelEntry> usedLabels;
    usedLabels.reserve(indices.size());

    std::vector<double> azErrors; // для MAE/медианы
    azErrors.reserve(indices.size());

    torch::NoGradGuard no_grad;

    for (size_t k = 0; k < indices.size(); ++k) {
        const auto &le = allLabels[indices[k]];
        usedLabels.push_back(le);

        // 4.1. WAV + спектрограмма + класс.
        torch::Tensor audio;
        try {
            audio = loadWav8Ch(datasetDir + "/" + normalizePath(le.file));
        } catch (const std::exception &e) {
            std::cerr << "skip " << le.file << ": " << e.what() << "\n";
            continue;
        }

        auto spec = computeSpectrogram(audio); // [8, F, T]
        auto input = spec.unsqueeze(0).to(device); // [1, 8, F, T]
        auto logits = model->forward(input); // [1, 7]
        auto probs = torch::softmax(logits, 1).squeeze(0);

        auto maxRes = probs.max(0);
        predClass[k] = std::get<1>(maxRes).item<int>();
        conf[k] = std::get<0>(maxRes).item<float>();

        // 4.2. Азимут — SRP-PHAT (только если ground truth есть).
        if (le.azimuthDeg >= 0.0f) {
            try {
                predAz[k] = computeSRP_PHAT(audio);
                trueAz[k] = le.azimuthDeg;
                azErrors.push_back(cyclicAzError(trueAz[k], predAz[k]));
            } catch (const std::exception &e) {
                std::cerr << "SRP-PHAT failed for " << le.file
                        << ": " << e.what() << "\n";
            }
        }

        // 4.3. Метрики класса.
        if (le.classId >= 0 && le.classId < 7 && predClass[k] >= 0) {
            res.confusion[le.classId][predClass[k]] += 1;
            if (predClass[k] == le.classId) res.classCorrect += 1;
        }

        if ((k + 1) % 20 == 0 || k + 1 == indices.size())
            std::cout << "  " << (k + 1) << "/" << indices.size() << "\r"
                    << std::flush;
    }
    std::cout << "\n";

    res.total = static_cast<int>(indices.size());
    res.classAccuracy = (res.total > 0)
                            ? (static_cast<double>(res.classCorrect) / res.total)
                            : 0.0;

    // 5. Азимутальные метрики.
    res.azTotal = static_cast<int>(azErrors.size());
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

    // 6. Запись результатов.
    const std::string base = outDir + "/" + split;
    writeEvalCsv(base + "_eval.csv",
                 usedLabels, predClass, conf, predAz, trueAz);
    writeConfusionCsv(base + "_confusion.csv", res.confusion);
    writeSummaryTxt(base + "_summary.txt", res);

    std::cout << "Wrote: " << base << "_eval.csv\n";
    std::cout << "Wrote: " << base << "_confusion.csv\n";
    std::cout << "Wrote: " << base << "_summary.txt\n";

    return res;
}
