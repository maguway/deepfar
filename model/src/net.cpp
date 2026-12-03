#include "net.h"

namespace deepfar {
    ClassifierNet::ClassifierNet() {
        features = torch::nn::Sequential(
            torch::nn::Conv2d(torch::nn::Conv2dOptions(8, 32, 3).padding(1)),
            torch::nn::BatchNorm2d(32),
            torch::nn::ReLU(),
            torch::nn::MaxPool2d(2),

            torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 64, 3).padding(1)),
            torch::nn::BatchNorm2d(64),
            torch::nn::ReLU(),
            torch::nn::MaxPool2d(2),

            torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 128, 3).padding(1)),
            torch::nn::BatchNorm2d(128),
            torch::nn::ReLU(),
            torch::nn::MaxPool2d(2)
        );
        register_module("features", features);

        // Per-head классы: 10 голов × 6 классов.
        classHead = torch::nn::Linear(128, MAX_OBJECTS_PER_FILE * NUM_CLASSES);
        register_module("classHead", classHead);

        // Per-head азимут: 10 голов × (sin, cos).
        azimuthHead = torch::nn::Linear(128, MAX_OBJECTS_PER_FILE * 2);
        register_module("azimuthHead", azimuthHead);
    }

    NetOutput ClassifierNet::forward(torch::Tensor x) {
        x = features->forward(x);
        x = torch::adaptive_avg_pool2d(x, {1, 1});
        x = x.flatten(1); // [B, 128]

        NetOutput out;
        out.classLogits = classHead->forward(x)
                .view({x.size(0), MAX_OBJECTS_PER_FILE, NUM_CLASSES}); // [B, 10, 6]
        out.azimuthSinCos = azimuthHead->forward(x)
                .view({x.size(0), MAX_OBJECTS_PER_FILE, 2}); // [B, 10, 2]
        return out;
    }
} // namespace deepfar
