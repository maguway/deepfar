#pragma once
// ============================================================
//  train_utils.h — общий код обучения (header-only).
//
//  Используется и train.cpp, и test_cuda.cpp, чтобы тест
//  измерял РЕАЛЬНЫЙ код обучения, а не его копию.
//
//  Положить в: model/include/train_utils.h
// ============================================================

#include "wav_loader.h"
#include "net.h"
#include "hungarian.h"

#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace deepfar {
    using ObjList = std::vector<std::pair<int, float> >; // (classId, azimuthDeg)

    // Включается в `train.exe --probe`: печатает внутренние шаги loss.
    inline bool g_lossDebug = false;

    // ------------------------------------------------------------
    //  Назначение «объект -> голова» (венгерский алгоритм).
    //  cm: N голов x K объектов (N >= K). Возвращает вектор длины K:
    //  для каждого объекта j — индекс головы i (или -1).
    //
    //  Самодостаточная реализация (e-maxx, «строк <= столбцов»):
    //  решает прямоугольный случай N > K, на котором прежний
    //  hungarianSolve(cm) зависал, и защищена от бесконечного цикла
    //  при нечисловых значениях стоимости.
    // ------------------------------------------------------------
    inline std::vector<int> hungarianAssign(const std::vector<std::vector<double> > &cm) {
        const int N = static_cast<int>(cm.size());
        const int K = N > 0 ? static_cast<int>(cm[0].size()) : 0;
        if (K == 0 || K > N) return {};

        // Транспонируем: строки = объекты (K), столбцы = головы (N), K <= N.
        std::vector<std::vector<double> > a(K, std::vector<double>(N, 0.0));
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < K; ++j) {
                const double c = cm[i][j];
                a[j][i] = std::isfinite(c) ? c : 1e9;
            }

        const double INF = 1e18;
        std::vector<double> u(K + 1, 0.0), v(N + 1, 0.0);
        std::vector<int> p(N + 1, 0), way(N + 1, 0);
        for (int i = 1; i <= K; ++i) {
            p[0] = i;
            int j0 = 0;
            std::vector<double> minv(N + 1, INF);
            std::vector<char> used(N + 1, 0);
            do {
                used[j0] = 1;
                const int i0 = p[j0];
                int j1 = 0;
                double delta = INF;
                for (int j = 1; j <= N; ++j) {
                    if (used[j]) continue;
                    const double cur = a[i0 - 1][j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
                if (j1 == 0) return std::vector<int>(K, -1); // защита от зацикливания
                for (int j = 0; j <= N; ++j) {
                    if (used[j]) {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    } else minv[j] -= delta;
                }
                j0 = j1;
            } while (p[j0] != 0);
            do {
                const int j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
            } while (j0 != 0);
        }

        std::vector<int> ans(K, -1);
        for (int j = 1; j <= N; ++j)
            if (p[j] != 0) ans[p[j] - 1] = j - 1;
        return ans;
    }

    inline void azToSinCos(float azDeg, float &s, float &c) {
        if (azDeg < 0.0f) {
            s = 0.0f;
            c = 0.0f;
            return;
        }
        const float r = azDeg * 3.14159265358979323846f / 180.0f;
        s = std::sin(r);
        c = std::cos(r);
    }

    inline int trainClassIdFromName(const std::string &name) {
        static const std::vector<std::string> names = {
            "Sub_Heavy", "Sub_Fast", "Sub_Stealth", "Sub_Rusty",
            "Sub_Medium", "Dolphin"
        };
        for (int i = 0; i < static_cast<int>(names.size()); ++i)
            if (names[i] == name) return i;
        return -1;
    }

    struct TrainEntry {
        std::string file;
        ObjList objects;
    };

    inline std::vector<TrainEntry> loadTrainEntries(const std::string &labelsPath) {
        std::ifstream f(labelsPath);
        if (!f) throw std::runtime_error("cannot open " + labelsPath);
        nlohmann::json j;
        f >> j;
        const nlohmann::json *arr = nullptr;
        if (j.is_array()) arr = &j;
        else if (j.contains("files") && j["files"].is_array()) arr = &j["files"];
        else throw std::runtime_error("unexpected labels.json structure");
        std::vector<TrainEntry> out;
        out.reserve(arr->size());
        for (const auto &e: *arr) {
            TrainEntry te;
            te.file = e.at("file").get<std::string>();
            if (e.contains("sources") && e["sources"].is_array()) {
                for (const auto &s: e["sources"]) {
                    const std::string cn = s.at("class").get<std::string>();
                    const int cid = trainClassIdFromName(cn);
                    if (cid < 0) continue;
                    const float az = s.value("azimuth_deg", 0.0f);
                    te.objects.emplace_back(cid, az);
                }
            }
            out.push_back(std::move(te));
        }
        return out;
    }

    // ============================================================
    //  Векторизованный Hungarian loss.
    //
    //    cost[b][i][j] = mean_c BCE(logit[b,i,c], onehot_j[c])
    //                    + (1 - dot(azPred[b,i], azTrue[b,j])) / 2
    //
    //    loss_b = ( sum_{пары} (bce + cosTerm)
    //               + 0.1 * sum_{лишние головы} max_c p ) / K_b     (K_b > 0)
    //    loss_b = mean BCE(logits, 0)                                (K_b == 0)
    //    loss   = mean_b loss_b
    //
    //  ВАЖНО: azPred перед dot нормируется до единичной длины, иначе
    //  член (1 - dot)/2 не ограничен снизу и loss расходится в минус.
    //
    //  ВАЖНО: нормировка на K — ПО КАЖДОМУ ФАЙЛУ. В прежней версии
    //  стояло `loss = loss / K` внутри цикла по файлам, т.е. делилась
    //  вся накопленная сумма (включая предыдущие файлы) — вес файлов
    //  в батче был неравномерным. Здесь это исправлено.
    //
    //  Реализация: цели переносятся на GPU одним копированием, матрица
    //  стоимости считается на GPU и копируется на CPU ОДИН раз за батч
    //  (для Hungarian), дальше ~30 векторных операций вместо сотен
    //  мелких.
    // ============================================================
    inline torch::Tensor bceLogits(const torch::Tensor &x, const torch::Tensor &t,
                                   int64_t reduction) {
        return torch::binary_cross_entropy_with_logits(
            x, t, torch::Tensor(), torch::Tensor(), reduction);
    }

    inline torch::Tensor hungarianLossBatch(
        const torch::Tensor &classLogits, // [B,10,6]
        const torch::Tensor &azPred, // [B,10,2]
        const std::vector<ObjList> &objects) {
        const int B = static_cast<int>(classLogits.size(0));
        constexpr int N = MAX_OBJECTS_PER_FILE;
        constexpr int C = NUM_CLASSES;
        const auto dev = classLogits.device();
        const auto optsF = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        const auto optsHostF = torch::TensorOptions().dtype(torch::kFloat32);
        const auto optsHostL = torch::TensorOptions().dtype(torch::kInt64);

        int maxK = 0;
        for (const auto &o: objects) maxK = std::max(maxK, static_cast<int>(o.size()));
        if (maxK == 0) {
            if (g_lossDebug)
                std::cout << "    [loss] во всех файлах нет объектов -> только BCE" << std::endl;
            return bceLogits(classLogits, torch::zeros_like(classLogits),
                             torch::Reduction::Mean);
        }
        if (g_lossDebug)
            std::cout << "    [loss] старт: B=" << B << ", maxK=" << maxK << std::endl;

        // (sin, cos) головы нормируем до единичной длины. Без этого член
        // (1 - dot)/2 не ограничен снизу: сеть уменьшает loss, раздувая длину
        // вектора, и loss уходит в минус до -1e6 и ниже (расхождение).
        const auto azN = azPred / azPred.norm(2, {-1}, true).clamp_min(1e-6);

        // --- 1. Цели на CPU -> один перенос на GPU ---
        std::vector<float> tgtH(static_cast<size_t>(B) * maxK * C, 0.0f);
        std::vector<float> azH(static_cast<size_t>(B) * maxK * 2, 0.0f);
        std::vector<int> Ks(B, 0);

        for (int b = 0; b < B; ++b) {
            const int K = static_cast<int>(objects[b].size());
            Ks[b] = K;
            for (int j = 0; j < K; ++j) {
                const int cls = objects[b][j].first;
                if (cls >= 0 && cls < C)
                    tgtH[(static_cast<size_t>(b) * maxK + j) * C + cls] = 1.0f;
                float s, c;
                azToSinCos(objects[b][j].second, s, c);
                azH[(static_cast<size_t>(b) * maxK + j) * 2 + 0] = s;
                azH[(static_cast<size_t>(b) * maxK + j) * 2 + 1] = c;
            }
        }
        // torch::tensor(vector) копирует данные -> безопасно.
        auto targets = torch::tensor(tgtH, optsHostF).view({B, maxK, C}).to(dev);
        auto azTrue = torch::tensor(azH, optsHostF).view({B, maxK, 2}).to(dev);

        // --- 2. Матрица стоимости на GPU (без графа), один .cpu() ---
        torch::Tensor costCpu;
        {
            torch::NoGradGuard ng;
            auto logitsE = classLogits.detach().unsqueeze(2).expand({B, N, maxK, C});
            auto tgtE = targets.unsqueeze(1).expand({B, N, maxK, C});
            auto bce = bceLogits(logitsE, tgtE, torch::Reduction::None).mean(-1); // [B,N,maxK]
            auto dot = torch::matmul(azN.detach(), azTrue.transpose(1, 2)); // [B,N,maxK]
            costCpu = (bce + (1.0 - dot) * 0.5).contiguous().cpu();
        }
        const float *costPtr = costCpu.data_ptr<float>();
        if (g_lossDebug) {
            std::cout << "    [loss] матрица стоимости " << costCpu.sizes()
                    << ", конечные значения: "
                    << (torch::isfinite(costCpu).all().item<bool>() ? "да" : "НЕТ (NaN/Inf!)")
                    << ", min=" << costCpu.min().item<float>()
                    << ", max=" << costCpu.max().item<float>() << std::endl;
        }

        // --- 3. Hungarian на CPU -> индексы пар ---
        std::vector<int64_t> pB, pI, pJ;
        std::vector<float> unusedH(static_cast<size_t>(B) * N, 0.0f);
        std::vector<float> emptyH(B, 0.0f);
        std::vector<float> invK(B, 1.0f);

        for (int b = 0; b < B; ++b) {
            const int K = Ks[b];
            if (K == 0) {
                emptyH[b] = 1.0f;
                continue;
            }

            std::vector<std::vector<double> > cm(N, std::vector<double>(K, 0.0));
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < K; ++j)
                    cm[i][j] = costPtr[(static_cast<size_t>(b) * N + i) * maxK + j];
            if (g_lossDebug)
                std::cout << "    [loss] hungarianAssign: файл " << b << ", K=" << K
                        << " (матрица " << N << "x" << K << ")..." << std::endl;
            const auto as = hungarianAssign(cm);
            if (g_lossDebug)
                std::cout << "    [loss] hungarianAssign готов, назначений: " << as.size() << std::endl;

            std::vector<char> used(N, 0);
            for (int j = 0; j < K; ++j) {
                const int i = (j < static_cast<int>(as.size())) ? as[j] : -1;
                if (i < 0) continue;
                used[i] = 1;
                pB.push_back(b);
                pI.push_back(i);
                pJ.push_back(j);
            }
            for (int i = 0; i < N; ++i)
                if (!used[i]) unusedH[static_cast<size_t>(b) * N + i] = 1.0f;

            invK[b] = 1.0f / static_cast<float>(K);
        }

        // --- 4. Loss: всё векторно ---
        auto toLong = [&](const std::vector<int64_t> &v) {
            return torch::tensor(v, optsHostL).to(dev);
        };
        auto toFloat = [&](const std::vector<float> &v) {
            return torch::tensor(v, optsHostF).to(dev);
        };

        auto idxB = toLong(pB);
        auto idxI = toLong(pI);
        auto idxJ = toLong(pJ);

        // Пары: BCE по классам + УГЛОВОЙ член азимута. [P]
        // Раньше было (1 - cos(Δθ))/2 — cos чётный, поэтому +Δθ и −Δθ
        // давали одинаковый loss, и модель не различала, в какую сторону
        // ошибаться (AzMAE застревал на ~27°). Теперь — |Δθ| в радианах
        // через atan2 разности (sin, cos): знак ошибки различается.
        auto bcePair = bceLogits(classLogits.index({idxB, idxI}),
                                 targets.index({idxB, idxJ}),
                                 torch::Reduction::None).mean(-1);
        auto azPredPair = azN.index({idxB, idxI}); // [P, 2]
        auto azTruePair = azTrue.index({idxB, idxJ}); // [P, 2]
        // Δθ = θ_pred − θ_true: считаем через atan2 от разности единичных
        // векторов (sinΔ, cosΔ) = (s_p*c_t − c_p*s_t, c_p*c_t + s_p*s_t).
        auto sinD = azPredPair.select(1, 0) * azTruePair.select(1, 1)
                    - azPredPair.select(1, 1) * azTruePair.select(1, 0);
        auto cosD = azPredPair.select(1, 1) * azTruePair.select(1, 1)
                    + azPredPair.select(1, 0) * azTruePair.select(1, 0);
        auto angRad = torch::atan2(sinD, cosD).abs(); // |Δθ|, [P], радианы
        auto cosPair = angRad; // |Δθ| в радианах

        // Сумма по парам каждого файла. [B]
        auto perFile = torch::zeros({B}, optsF).index_add(0, idxB, bcePair + cosPair);

        // Штраф за уверенные «лишние» головы.
        auto probs = torch::sigmoid(classLogits); // [B,N,C]
        auto headMax = std::get<0>(probs.max(2)); // [B,N]
        auto unusedMask = toFloat(unusedH).view({B, N});
        perFile = (perFile + 0.1 * (headMax * unusedMask).sum(1)) * toFloat(invK);

        // Пустые файлы (K == 0): BCE к нулям по всем головам.
        auto emptyLoss = bceLogits(classLogits, torch::zeros_like(classLogits),
                                   torch::Reduction::None).mean({1, 2}); // [B]
        perFile = perFile + emptyLoss * toFloat(emptyH);

        return perFile.mean();
    }

    // ============================================================
    //  Фоновая подготовка батчей.
    //
    //  Отдельный поток читает WAV, собирает батч [B,8,N] и (для CUDA)
    //  кладёт его в pinned-память, чтобы копия на GPU могла быть
    //  асинхронной (non_blocking).
    // ============================================================
    struct Batch {
        torch::Tensor audio; // [B, 8, N], CPU (pinned, если CUDA)
        std::vector<ObjList> objs;
    };

    class BatchPrefetcher {
    public:
        BatchPrefetcher(const std::vector<TrainEntry> &entries,
                        std::vector<size_t> order,
                        int batchSize,
                        bool pin,
                        size_t depth = 4)
            : entries_(entries),
              order_(std::move(order)),
              batchSize_(static_cast<size_t>(batchSize)),
              pin_(pin),
              depth_(depth) {
            worker_ = std::thread([this] { run(); });
        }

        ~BatchPrefetcher() {
            {
                std::lock_guard<std::mutex> lk(m_);
                stop_ = true;
            }
            cvNotFull_.notify_all();
            if (worker_.joinable()) worker_.join();
        }

        BatchPrefetcher(const BatchPrefetcher &) = delete;

        BatchPrefetcher &operator=(const BatchPrefetcher &) = delete;

        // false — батчи закончились.
        bool next(Batch &out) {
            std::unique_lock<std::mutex> lk(m_);
            cvNotEmpty_.wait(lk, [&] { return !q_.empty() || done_; });
            if (err_) std::rethrow_exception(err_);
            if (q_.empty()) return false;
            out = std::move(q_.front());
            q_.pop_front();
            lk.unlock();
            cvNotFull_.notify_one();
            return true;
        }

    private:
        void run() {
            try {
                for (size_t i = 0; i < order_.size(); i += batchSize_) {
                    const size_t end = std::min(i + batchSize_, order_.size());

                    Batch b;
                    std::vector<torch::Tensor> audios;
                    audios.reserve(end - i);
                    for (size_t j = i; j < end; ++j) {
                        const auto &te = entries_[order_[j]];
                        audios.push_back(loadWav8Ch("dataset/" + te.file));
                        b.objs.push_back(te.objects);
                    }
                    b.audio = torch::stack(audios);
                    if (pin_) b.audio = b.audio.pin_memory();

                    std::unique_lock<std::mutex> lk(m_);
                    cvNotFull_.wait(lk, [&] { return q_.size() < depth_ || stop_; });
                    if (stop_) return;
                    q_.push_back(std::move(b));
                    lk.unlock();
                    cvNotEmpty_.notify_one();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(m_);
                err_ = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                done_ = true;
            }
            cvNotEmpty_.notify_all();
        }

        const std::vector<TrainEntry> &entries_;
        std::vector<size_t> order_;
        size_t batchSize_;
        bool pin_;
        size_t depth_;

        std::mutex m_;
        std::condition_variable cvNotEmpty_;
        std::condition_variable cvNotFull_;
        std::deque<Batch> q_;
        bool done_ = false;
        bool stop_ = false;
        std::exception_ptr err_;

        std::thread worker_; // последним: стартует, когда всё остальное готово
    };
} // namespace deepfar
