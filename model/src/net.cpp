#include "net.h"

namespace deepfar
{
    ClassifierNet::ClassifierNet()
    {
        conv1 = torch::nn::Conv2d(torch::nn::Conv2dOptions(8, 32, 3).padding(1));
        conv2 = torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 64, 3).padding(1));
        conv3 = torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 128, 3).padding(1));
        classifier = torch::nn::Linear(128, MAX_OBJECTS_PER_FILE * NUM_CLASSES);
        azimuthHead = torch::nn::Linear(128, MAX_OBJECTS_PER_FILE * 2);

        register_module("conv1", conv1);
        register_module("conv2", conv2);
        register_module("conv3", conv3);
        register_module("classifier", classifier);
        register_module("azimuthHead", azimuthHead);
    }

    NetOutput ClassifierNet::forward(torch::Tensor x)
    {
        x = torch::relu(conv1->forward(x));
        x = torch::max_pool2d(x, 2);

        x = torch::relu(conv2->forward(x));
        x = torch::max_pool2d(x, 2);

        x = torch::relu(conv3->forward(x));
        x = torch::max_pool2d(x, 2);

        x = x.mean(3).mean(2); // GAP (два mean по одной оси — быстро на CUDA)

        NetOutput out;
        out.classLogits = classifier->forward(x)
                                    .view({x.size(0), MAX_OBJECTS_PER_FILE, NUM_CLASSES});
        out.azimuthSinCos = azimuthHead->forward(x)
                                       .view({x.size(0), MAX_OBJECTS_PER_FILE, 2});
        return out;
    }
} // namespace deepfar
