#pragma once

#include "net.h"   // NUM_CLASSES, MAX_OBJECTS_PER_FILE

#include <string>
#include <vector>
#include <torch/torch.h>

namespace deepfar {
    // ============================================================
    //  eval.h (Multi, per-head).
    //
    //  Метрики:
    //    - multi-label классы: precision/recall/F1 по 6 классам.
    //      Файл → «есть ли класс c» (по любому объекту). Pred:
    //      голова i считается «уверенной за класс c», если
    //      sigmoid(logit_i[c]) > 0.5, и Hungarian сопоставил её.
    //    - MAE / median по азимутам сопоставленных пар (Hungarian).
    //    - detection: true объектов, matched пар.
    //
    //  Ocean (фон) не класс: файл без объектов = все классы 0.
    //
    //  splits: "val" (20% по хешу filepath, как в train), "all".
    // ============================================================

    struct EvalResult {
        std::string split;
        int total = 0;

        // Multi-label классы (по файлам).
        int tp[NUM_CLASSES] = {};
        int fp[NUM_CLASSES] = {};
        int fn[NUM_CLASSES] = {};

        // Азимут: только сопоставленные пары.
        int azPairs = 0;
        double azMaeDeg = 0.0;
        double azMedianErrDeg = 0.0;

        // Detection.
        int detTrue = 0;
        int detMatched = 0;
    };

    EvalResult evaluateModel(const std::string &datasetDir,
                             const std::string &labelsPath,
                             const std::string &modelPath,
                             const std::string &split,
                             const std::string &outDir);
} // namespace deepfar
