#define NOMINMAX
#include "dataset.h"
#include "wav_loader.h"
#include "features.h"
#include "net.h"
#include <iostream>
#include <windows.h>
#include <algorithm>
#include <random>

using namespace deepfar;

int main()
{
    SetConsoleOutputCP(CP_UTF8);

    // --- 1. Автоопределение устройства ---
    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available())
    {
        device = torch::Device(torch::kCUDA);
        std::cout << "CUDA is available! Training on GPU.\n";
    }
    else
    {
        std::cout << "Training on CPU. (This might take a while)\n";
    }

    // --- 2. Загрузка датасета ---
    Dataset dataset("dataset");
    auto [trainIdx, valIdx] = dataset.split();
    std::cout << "Train samples: " << trainIdx.size()
        << ", Val samples: " << valIdx.size() << "\n";

    // --- 3. Создание модели ---
    auto model = std::make_shared<ClassifierNet>();
    model->to(device);

    // --- 4. Оптимизатор и Loss ---
    // Скорость обучения 0.001, но с шаговым планировщиком
    torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(1e-3));
    torch::nn::CrossEntropyLoss criterion;

    // Планировщик: каждые 10 эпох уменьшаем скорость обучения в 2 раза
    // (помогает сети "успокоиться" и точнее настроить веса в конце)
    auto scheduler = torch::optim::StepLR(optimizer, /*step_size=*/10, /*gamma=*/0.5);

    // --- 5. Параметры обучения ---
    const int epochs = 30; // Полноценное обучение
    const int batch_size = 16; // Чуть больше батч — стабильнее градиент

    float best_val_acc = 0.0f;

    std::cout << "Starting full training for " << epochs << " epochs...\n\n";

    for (int epoch = 1; epoch <= epochs; ++epoch)
    {
        // ================= TRAIN =================
        model->train();
        float running_loss = 0.0;
        int train_correct = 0;
        int train_total = 0;

        // Перемешиваем индексы тренировочной выборки каждую эпоху
        std::vector<size_t> shuffled_train = trainIdx;
        std::mt19937 g(epoch);
        std::shuffle(shuffled_train.begin(), shuffled_train.end(), g);

        for (size_t i = 0; i < shuffled_train.size(); i += batch_size)
        {
            size_t end = std::min(i + batch_size, shuffled_train.size());
            std::vector<torch::Tensor> batch_specs;
            std::vector<int64_t> batch_labels;

            for (size_t j = i; j < end; ++j)
            {
                const auto& sample = dataset.get(shuffled_train[j]);
                auto audio = loadWav8Ch(sample.filepath);
                auto spec = computeSpectrogram(audio);
                batch_specs.push_back(spec);
                batch_labels.push_back(sample.classId);
            }

            auto inputs = torch::stack(batch_specs).to(device);
            auto targets = torch::tensor(batch_labels).to(device);

            optimizer.zero_grad();
            auto outputs = model->forward(inputs);
            auto loss = criterion(outputs, targets);

            loss.backward();
            optimizer.step();

            running_loss += loss.item<float>();
            auto pred = outputs.argmax(1);
            train_correct += pred.eq(targets).sum().item<int>();
            train_total += targets.size(0);
        }

        float train_acc = 100.0f * train_correct / train_total;
        float avg_train_loss = running_loss / (train_total / (float)batch_size);

        // ================= VALIDATION =================
        model->eval();
        int val_correct = 0;
        int val_total = 0;
        float val_loss = 0.0;

        torch::NoGradGuard no_grad;
        for (size_t i = 0; i < valIdx.size(); i += batch_size)
        {
            size_t end = std::min(i + batch_size, valIdx.size());
            std::vector<torch::Tensor> batch_specs;
            std::vector<int64_t> batch_labels;

            for (size_t j = i; j < end; ++j)
            {
                const auto& sample = dataset.get(valIdx[j]);
                auto audio = loadWav8Ch(sample.filepath);
                auto spec = computeSpectrogram(audio);
                batch_specs.push_back(spec);
                batch_labels.push_back(sample.classId);
            }

            auto inputs = torch::stack(batch_specs).to(device);
            auto targets = torch::tensor(batch_labels).to(device);

            auto outputs = model->forward(inputs);
            auto loss = criterion(outputs, targets);
            val_loss += loss.item<float>();

            auto pred = outputs.argmax(1);
            val_correct += pred.eq(targets).sum().item<int>();
            val_total += targets.size(0);
        }

        float val_acc = 100.0f * val_correct / val_total;
        float avg_val_loss = val_loss / (val_total / (float)batch_size);

        // Шаг планировщика
        scheduler.step();

        std::cout << "Epoch [" << epoch << "/" << epochs << "] "
            << "Train Loss: " << avg_train_loss << ", "
            << "Train Acc: " << train_acc << "% | "
            << "Val Loss: " << avg_val_loss << ", "
            << "Val Acc: " << val_acc << "%";

        // ================= SAVE BEST =================
        if (val_acc > best_val_acc)
        {
            best_val_acc = val_acc;
            torch::save(model, "deepfar_model.pt");
            std::cout << "  [*] Saved best model (Val Acc: " << best_val_acc << "%)";
        }
        std::cout << "\n";
    }

    std::cout << "\nTraining complete! Best Val Accuracy: " << best_val_acc << "%\n";
    std::cout << "Model saved to: deepfar_model.pt\n";

    return 0;
}
