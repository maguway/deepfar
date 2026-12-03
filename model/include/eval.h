#pragma once

#include <string>
#include <vector>
#include <torch/torch.h>
#include <net.h>

namespace deepfar {
    // ============================================================
    //  eval.h (Multi).
    //
    //  Метрики на датасете:
    //    - class precision/recall/F1 по 6 классам (multi-label);
    //    - MAE / median по азимутам СОПОСТАВЛЕННЫХ пар (Hungarian);
    //    - detection: сколько объектов пропущено / лишних.
    //
    //  Сопоставление — Hungarian по той же стоимости, что в
    //  train.cpp: BCE(classes) + cosine(azimuth).
    //
    //  Ocean (фон) не считается классом: файл без активных
    //  объектов = все 6 классов = 0.
    //
    //  splits:
    //    - "val"  — 20% (детерминированный хеш filepath, как в train);
    //    - "all"  — все файлы.
    // ============================================================

    struct EvalResult {
        std::string split;
        int total = 0;

        // Multi-label классы (усреднение по файлам).
        // Для каждого класса c:
        //   tp = файлов, где c есть в true и pred;
        //   fp = c есть в pred, нет в true;
        //   fn = c есть в true, нет в pred.
        int tp[NUM_CLASSES] = {};
        int fp[NUM_CLASSES] = {};
        int fn[NUM_CLASSES] = {};

        // Азимут: только сопоставленные пары (Hungarian).
        int azPairs = 0;
        double azMaeDeg = 0.0;
        double azMedianErrDeg = 0.0;

        // Detection: сколько истинных объектов не сопоставлено
        // (miss) и сколько предсказанных голов назначено «в пустоту»
        // (false positive). Оцениваем по порогу sigmoid 0.5.
        int detTrue = 0;
        int detMatched = 0;
    };

    EvalResult evaluateModel(const std::string &datasetDir,
                             const std::string &labelsPath,
                             const std::string &modelPath,
                             const std::string &split,
                             const std::string &outDir);
} // namespace deepfar
