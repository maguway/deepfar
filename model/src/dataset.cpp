#include "dataset.h"
#include <filesystem>
#include <iostream>
#include <algorithm>
#include <random>
#include <fstream>
#include "nlohmann/json.hpp"

namespace fs = std::filesystem;
using namespace deepfar;

Dataset::Dataset(const std::string &datasetDir) {
    // Наши 7 классов (порядок важен!)
    std::vector<std::string> classes = {
        "Sub_Heavy", "Sub_Fast", "Sub_Stealth", "Sub_Rusty", "Sub_Medium", "Dolphin", "OceanNoise"
    };

    for (int i = 0; i < classes.size(); ++i) {
        fs::path classPath = fs::path(datasetDir) / classes[i];
        if (!fs::exists(classPath)) {
            std::cerr << "Warning: class dir not found: " << classPath << "\n";
            continue;
        }
        for (const auto &entry: fs::directory_iterator(classPath)) {
            if (entry.path().extension() == ".wav") {
                samples_.push_back({entry.path().string(), i});
            }
        }
    }

    // ДЕТЕРМИНИРОВАННЫЙ ПОРЯДОК.
    // fs::directory_iterator не гарантирует порядок обхода.
    // Сортируем по filepath, чтобы индексы в samples_ были
    // стабильны между запусками и платформами.
    std::sort(samples_.begin(), samples_.end(),
              [](const Sample &a, const Sample &b) {
                  return a.filepath < b.filepath;
              });

    std::cout << "Loaded " << samples_.size() << " samples from " << datasetDir << "\n";
}

std::pair<std::vector<size_t>, std::vector<size_t>>
Dataset::split(const std::string& splitPath)
{
    std::vector<size_t> trainIdx;
    std::vector<size_t> valIdx;

    // 1. Пробуем загрузить ранее сохранённый сплит.
    if (loadSplit(splitPath, trainIdx, valIdx) && splitMatches(trainIdx, valIdx))
    {
        std::cout << "Loaded split from " << splitPath
                  << " (train=" << trainIdx.size()
                  << ", val=" << valIdx.size() << ")\n";
        return {trainIdx, valIdx};
    }

    // 2. Считаем стратифицированный сплит заново.
    //    Для каждого класса отдельно перемешиваем его индексы
    //    фиксированным seed и берём 80/20.
    constexpr size_t NUM_CLASSES = 7;
    constexpr unsigned SPLIT_SEED = 42;
    constexpr double TRAIN_FRAC = 0.8;

    std::vector<std::vector<size_t>> byClass(NUM_CLASSES);
    for (size_t i = 0; i < samples_.size(); ++i)
    {
        const int c = samples_[i].classId;
        if (c >= 0 && c < static_cast<int>(NUM_CLASSES))
            byClass[c].push_back(i);
        else
            std::cerr << "Warning: sample " << i
                      << " has invalid classId " << c << "\n";
    }

    std::mt19937 g(SPLIT_SEED);
    for (auto& vec : byClass)
    {
        std::shuffle(vec.begin(), vec.end(), g);

        const size_t n = vec.size();
        const size_t nTrain = static_cast<size_t>(n * TRAIN_FRAC);
        // Гарантируем хотя бы по одному в val, если класс непустой.
        const size_t nVal = (n > 0 && n - nTrain == 0) ? 1 : (n - nTrain);
        const size_t nTrainFinal = n - nVal;

        trainIdx.insert(trainIdx.end(), vec.begin(), vec.begin() + nTrainFinal);
        valIdx.insert(valIdx.end(), vec.begin() + nTrainFinal, vec.end());
    }

    // Перемешиваем итоговые списки — порядок не должен зависеть
    // от порядка классов.
    std::shuffle(trainIdx.begin(), trainIdx.end(), g);
    std::shuffle(valIdx.begin(), valIdx.end(), g);

    std::cout << "Computed stratified split (train=" << trainIdx.size()
              << ", val=" << valIdx.size() << ")\n";

    // 3. Сохраняем — чтобы в следующий раз загрузить.
    if (!saveSplit(splitPath, trainIdx, valIdx))
        std::cerr << "Warning: could not save split to " << splitPath << "\n";

    return {trainIdx, valIdx};
}

bool Dataset::saveSplit(const std::string& path,
                        const std::vector<size_t>& trainIdx,
                        const std::vector<size_t>& valIdx) const
{
    try
    {
        // Создаём директорию, если её нет.
        const fs::path p(path);
        if (p.has_parent_path())
            fs::create_directories(p.parent_path());

        nlohmann::json j;
        j["version"] = 1;
        j["num_samples"] = samples_.size();
        j["train"] = trainIdx;
        j["val"]   = valIdx;

        // Сохраняем filepath всех сэмплов — для проверки соответствия.
        std::vector<std::string> files;
        files.reserve(samples_.size());
        for (const auto& s : samples_) files.push_back(s.filepath);
        j["files"] = files;

        std::ofstream f(path);
        if (!f) return false;
        f << j.dump(2);
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "saveSplit error: " << e.what() << "\n";
        return false;
    }
}

bool Dataset::loadSplit(const std::string& path,
                        std::vector<size_t>& trainIdx,
                        std::vector<size_t>& valIdx) const
{
    std::ifstream f(path);
    if (!f) return false;

    try
    {
        nlohmann::json j;
        f >> j;

        if (!j.contains("train") || !j.contains("val") ||
            !j.contains("num_samples") || !j.contains("files"))
            return false;

        if (j["num_samples"].get<size_t>() != samples_.size())
            return false;

        // Проверяем, что filepath совпадают (датасет не изменился).
        const auto files = j["files"].get<std::vector<std::string>>();
        if (files.size() != samples_.size())
            return false;
        for (size_t i = 0; i < samples_.size(); ++i)
            if (files[i] != samples_[i].filepath)
                return false;

        trainIdx = j["train"].get<std::vector<size_t>>();
        valIdx   = j["val"].get<std::vector<size_t>>();
        return true;
    }
    catch (const std::exception& e)
    {
        std::cerr << "loadSplit error: " << e.what() << "\n";
        return false;
    }
}

bool Dataset::splitMatches(const std::vector<size_t>& trainIdx,
                           const std::vector<size_t>& valIdx) const
{
    // Все индексы в диапазоне, без пересечений, покрывают всё.
    std::vector<bool> seen(samples_.size(), false);
    for (size_t i : trainIdx)
    {
        if (i >= samples_.size() || seen[i]) return false;
        seen[i] = true;
    }
    for (size_t i : valIdx)
    {
        if (i >= samples_.size() || seen[i]) return false;
        seen[i] = true;
    }
    for (bool s : seen) if (!s) return false;
    return true;
}