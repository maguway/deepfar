#define NOMINMAX
#include "eval.h"

#include <filesystem>
#include <iostream>
#include <windows.h>

namespace fs = std::filesystem;
using namespace deepfar;

// ------------------------------------------------------------
//  eval.exe — оценка обученной модели по датасету.
//
//  Использование:
//    eval.exe            -> прогон по val-сплиту
//    eval.exe all        -> прогон по всему датасету
//    eval.exe val        -> прогон по val-сплиту
//
//  Пути — относительные от корня проекта:
//    dataset/          — датасет
//    dataset/labels.json
//    deepfar_model.pt  — обученная модель
//    results/          — сюда пишем CSV/TXT
// ------------------------------------------------------------
int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    // Фиксируем CWD = корень проекта.
    // MSVC кладёт exe в build/model/Release/, т.е. на ТРИ уровня ниже корня.
    // CLion может класть в cmake-build-debug/model/, т.е. на ДВА уровня.
    // Проверяем оба варианта.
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
    if (argc >= 2)
    {
        split = argv[1];
        if (split != "all" && split != "val")
        {
            std::cerr << "usage: eval.exe [all|val]\n";
            return 1;
        }
    }

    try
    {
        EvalResult r = evaluateModel(
            /*datasetDir=*/"dataset",
            /*labelsPath=*/"dataset/labels.json",
            /*modelPath=*/"deepfar_model.pt",
            /*split=*/split,
            /*splitPath=*/"results/split.json",
            /*outDir=*/"results");

        std::cout << "\n=== RESULT (" << r.split << ") ===\n";
        std::cout << "Files:         " << r.total << "\n";
        std::cout << "Class correct: " << r.classCorrect << " / " << r.total
                  << " (" << (r.classAccuracy * 100.0) << "%)\n";
        std::cout << "Azimuth MAE:   " << r.azMaeDeg << " deg"
                  << " (median " << r.azMedianErrDeg << " deg, "
                  << r.azTotal << " files)\n";
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}