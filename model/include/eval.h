#pragma once

#include <string>
#include <vector>
#include <torch/torch.h>

namespace deepfar {
    // ============================================================
    //  eval.h — оценка обученной модели по датасету.
    //
    //  Задача: пройти по файлам датасета, для каждого:
    //    1) загрузить WAV 8ch -> спектрограмма [8, F, T];
    //    2) прогнать через ClassifierNet -> предсказанный класс;
    //    3) прогнать SRP-PHAT -> предсказанный азимут;
    //    4) сравнить с ground truth из dataset/labels.json.
    //
    //  Считаем:
    //    - accuracy по классам (общая + confusion matrix 7x7);
    //    - MAE по азимуту (циклическая: min(|d|, 360-|d|));
    //    - для OceanNoise (sources: []) азимут НЕ учитываем в MAE.
    //
    //  Результаты пишем в results/:
    //    - eval_<split>.csv        — построчно (файл, true, pred, conf, az_true, az_pred, err)
    //    - confusion_<split>.csv   — матрица 7x7
    //    - summary_<split>.txt     — сводка (accuracy, MAE, per-class)
    //  где <split> = "all" или "val".
    // ============================================================

    // Одна запись ground truth из labels.json.
    struct LabelEntry {
        std::string file; // относительный путь от dataset/ (как в labels.json)
        std::string className; // "Sub_Heavy", ..., "OceanNoise"
        int classId = -1; // 0..6 (порядок как в Dataset)
        float azimuthDeg = -1.0f; // -1 если sources: [] (OceanNoise)
    };

    // Парсит dataset/labels.json -> вектор LabelEntry.
    // Путь относительный от корня проекта: "dataset/labels.json".
    std::vector<LabelEntry> loadLabels(const std::string &labelsPath);

    // Результат одного прогона (all или val).
    struct EvalResult {
        std::string split; // "all" или "val"
        int total = 0; // сколько файлов обработано
        int classCorrect = 0; // сколько классов угадано
        double classAccuracy = 0.0;

        // Confusion matrix [7][7]: строка = true, столбец = pred.
        int confusion[7][7] = {};

        // Азимут: считаем только там, где ground truth azimuthDeg >= 0.
        int azTotal = 0;
        double azMaeDeg = 0.0; // MAE в градусах (циклическая)
        double azMedianErrDeg = 0.0;
    };

    // Основная функция: прогоняет модель по датасету.
    //
    //   datasetDir  — "dataset" (от корня проекта)
    //   labelsPath  — "dataset/labels.json"
    //   modelPath   — "deepfar_model.pt"
    //   split       — "all" или "val"
    //   splitPath   — "results/split.json" (используется только для split=="val")
    //   outDir      — "results"
    //
    // Возвращает EvalResult и пишет CSV/TXT в outDir.
    EvalResult evaluateModel(const std::string &datasetDir,
                             const std::string &labelsPath,
                             const std::string &modelPath,
                             const std::string &split,
                             const std::string &splitPath,
                             const std::string &outDir);
} // namespace deepfar
