#pragma once
#include <string>
#include <vector>
#include <torch/torch.h>

namespace deepfar {
    struct Sample {
        std::string filepath;
        int classId;
    };

    class Dataset {
    public:
        // Загружает labels.json и сканирует папку dataset/
        Dataset(const std::string &datasetDir);

        size_t size() const { return samples_.size(); }
        const Sample &get(size_t index) const { return samples_[index]; }

        // Возвращает список индексов для train и val (80/20).
        //
        // Сплит СТРАТИФИЦИРОВАН по классам и ДЕТЕРМИНИРОВАН:
        //   - samples_ отсортирован по filepath в конструкторе;
        //   - для каждого класса отдельно перемешиваются его индексы
        //     фиксированным seed, 80% -> train, 20% -> val;
        //   - результат сохраняется в <splitPath> (JSON) и
        //     переиспользуется при следующем запуске, если датасет
        //     не изменился (совпадают размер и filepath всех сэмплов).
        //
        // splitPath по умолчанию — "results/split.json" (относительно
        // корня проекта; CWD выставляется в main()).
        std::pair<std::vector<size_t>, std::vector<size_t> >
        split(const std::string &splitPath = "results/split.json");

    private:
        std::vector<Sample> samples_;

        // Сохранить/загрузить сплит. Возвращают true при успехе.
        bool saveSplit(const std::string &path,
                       const std::vector<size_t> &trainIdx,
                       const std::vector<size_t> &valIdx) const;

        bool loadSplit(const std::string &path,
                       std::vector<size_t> &trainIdx,
                       std::vector<size_t> &valIdx) const;

        // Проверка, что загруженный сплит соответствует текущему samples_.
        bool splitMatches(const std::vector<size_t> &trainIdx,
                          const std::vector<size_t> &valIdx) const;
    };
} // namespace deepfar
