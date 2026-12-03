#include "wav_loader.h"
#include <fstream>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <iostream>

namespace deepfar
{
    torch::Tensor loadWav8Ch(const std::string& filepath)
    {
        std::ifstream f(filepath, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open file: " + filepath);

        char riff[4], wave[4];
        uint32_t riffSize;
        f.read(riff, 4);
        f.read(reinterpret_cast<char*>(&riffSize), 4);
        f.read(wave, 4);

        if (std::string(riff, 4) != "RIFF" || std::string(wave, 4) != "WAVE")
        {
            throw std::runtime_error("Not a RIFF/WAVE file: " + filepath);
        }

        uint16_t audioFormat = 0, numChannels = 0, bitsPerSample = 0;
        uint32_t sampleRate = 0, dataSize = 0;

        while (f)
        {
            char chunkId[4];
            uint32_t chunkSize;
            f.read(chunkId, 4);
            f.read(reinterpret_cast<char*>(&chunkSize), 4);
            if (!f) break;

            std::string id(chunkId, 4);
            if (id == "fmt ")
            {
                f.read(reinterpret_cast<char*>(&audioFormat), 2);
                f.read(reinterpret_cast<char*>(&numChannels), 2);
                f.read(reinterpret_cast<char*>(&sampleRate), 4);
                f.seekg(6, std::ios::cur); // skip byteRate & blockAlign
                f.read(reinterpret_cast<char*>(&bitsPerSample), 2);
                if (chunkSize > 16) f.seekg(chunkSize - 16, std::ios::cur);
            }
            else if (id == "data")
            {
                dataSize = chunkSize;
                break;
            }
            else
            {
                f.seekg(chunkSize, std::ios::cur);
            }
        }

        if (audioFormat != 3 || bitsPerSample != 32 || numChannels != 8 || sampleRate != 22050)
        {
            throw std::runtime_error("Unsupported WAV format. Expected: float32, 8ch, 22050Hz.");
        }

        const int numSamples = dataSize / (numChannels * sizeof(float));
        std::vector<float> buffer(numSamples * numChannels);
        f.read(reinterpret_cast<char*>(buffer.data()), dataSize);

        auto options = torch::TensorOptions().dtype(torch::kFloat32);
        torch::Tensor tensor = torch::from_blob(buffer.data(), {numSamples, numChannels}, options);

        // Транспонируем в [8, N] и делаем непрерывным в памяти
        return tensor.transpose(0, 1).contiguous();
    }
} // namespace deepfar
