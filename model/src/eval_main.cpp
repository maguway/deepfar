#define NOMINMAX
#include "eval.h"

#include <filesystem>
#include <iostream>
#include <windows.h>

namespace fs = std::filesystem;
using namespace deepfar;

// ------------------------------------------------------------
//  eval.exe — оценка обученной модели (Multi).
//
//  Использование:
//    eval.exe            -> val-сплит (20% по хешу filepath)
//    eval.exe all        -> весь датасет
//    eval.exe val        -> val-сплит
//
//  Пути — относительные от корня проекта:
//    dataset/          — датасет
//    dataset/labels.json
//    deepfar_model.pt  — обученная модель
//    results/          — CSV/TXT
// ------------------------------------------------------------
int main(int argc, char **argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    // CWD = корень проекта (2 или 3 уровня вверх от exe).
    {
        fs::path exeDir = fs::absolute(argv[0]).parent_path();
        fs::path root2 = exeDir / ".." / "..";
        fs::path root3 = exeDir / ".." / ".." / "..";

        if (fs::exists(root2 / "dataset") && fs::exists(root2 / "CMakeLists.txt"))
            fs::current_path(fs::weakly_canonical(root2));
        else if (fs::exists(root3 / "dataset") && fs::exists(root3 / "CMakeLists.txt"))
            fs::current_path(fs::weakly_canonical(root3));
        else
            std::cerr << "warning: project root not found, CWD unchanged\n";
    }

    std::cout << "=== deepfar eval ===\n";
    std::cout << "CWD: " << fs::current_path().string() << "\n";

    std::string split = "val";
    if (argc >= 2) {
        split = argv[1];
        if (split != "all" && split != "val") {
            std::cerr << "usage: eval.exe [all|val]\n";
            return 1;
        }
    }

    try {
        EvalResult r = evaluateModel(
            /*datasetDir=*/"dataset",
                           /*labelsPath=*/"dataset/labels.json",
                           /*modelPath=*/"deepfar_model.pt",
                           /*split=*/split,
                           /*outDir=*/"results");

        std::cout << "\n=== RESULT (" << r.split << ") ===\n";
        std::cout << "Files:         " << r.total << "\n";
        std::cout << "Azimuth pairs: " << r.azPairs << "\n";
        std::cout << "Azimuth MAE:   " << r.azMaeDeg << " deg"
                << " (median " << r.azMedianErrDeg << " deg)\n";
        std::cout << "Detection:     true=" << r.detTrue
                << ", matched=" << r.detMatched
                << " (" << (r.detTrue > 0
                                ? 100.0 * r.detMatched / r.detTrue
                                : 0.0) << "% recall)\n";
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
