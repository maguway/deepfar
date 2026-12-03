#include "generator.h"
#include "params.h"

#include <iostream>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <filesystem>
#include <random>
#include <memory>

namespace fs = std::filesystem;

namespace hydro {
    // ------------------------------------------------------------
    //  Заполнить OceanNoiseParams значениями по умолчанию из params.h.
    // ------------------------------------------------------------
    static void fillOceanDefaults(OceanNoiseParams &op) {
        op.level = OCEAN_LEVEL;
        op.rumbleWeight = OCEAN_RUMBLE_WEIGHT;
        op.midWeight = OCEAN_MID_WEIGHT;
        op.hissWeight = OCEAN_HISS_WEIGHT;
        op.rumbleSlope = OCEAN_RUMBLE_SLOPE;
        op.midSlope = OCEAN_MID_SLOPE;
        op.hissSlope = OCEAN_HISS_SLOPE;
        op.spikeRate = OCEAN_SPIKE_RATE;
        op.spikeAmp = OCEAN_SPIKE_AMP;
        op.spikeSpatialFrac = OCEAN_SPIKE_SPATIAL_FRAC;
        op.dropTauMinMs = OCEAN_DROP_TAU_MIN_MS;
        op.dropTauMaxMs = OCEAN_DROP_TAU_MAX_MS;
        op.bubbleTauMinMs = OCEAN_BUBBLE_TAU_MIN_MS;
        op.bubbleTauMaxMs = OCEAN_BUBBLE_TAU_MAX_MS;
        op.bubbleFreqStartMin = OCEAN_BUBBLE_F0_MIN;
        op.bubbleFreqStartMax = OCEAN_BUBBLE_F0_MAX;
        op.bubbleFreqEndMin = OCEAN_BUBBLE_F1_MIN;
        op.bubbleFreqEndMax = OCEAN_BUBBLE_F1_MAX;
        op.clickTauMinMs = OCEAN_CLICK_TAU_MIN_MS;
        op.clickTauMaxMs = OCEAN_CLICK_TAU_MAX_MS;
        op.echoCount = OCEAN_ECHO_COUNT;
        op.echoDelayMinMs = OCEAN_ECHO_DELAY_MIN_MS;
        op.echoDelayMaxMs = OCEAN_ECHO_DELAY_MAX_MS;
        op.echoGainMin = OCEAN_ECHO_GAIN_MIN;
        op.echoGainMax = OCEAN_ECHO_GAIN_MAX;
        op.echoAzSpreadDeg = OCEAN_ECHO_AZ_SPREAD_DEG;
        op.waveRate = OCEAN_WAVE_RATE;
        op.waveAmp = OCEAN_WAVE_AMP;
        op.waveDurationMinS = OCEAN_WAVE_DURATION_MIN_S;
        op.waveDurationMaxS = OCEAN_WAVE_DURATION_MAX_S;
        op.waveSpatialFrac = OCEAN_WAVE_SPATIAL_FRAC;
        op.modulationDepth = OCEAN_MODULATION_DEPTH;
        op.modulationHz = OCEAN_MODULATION_HZ;
    }

    // ============================================================
    //  Конкретные акустические сигнатуры (5 аппаратов).
    // ============================================================
    static const std::vector<VesselProfile> g_vesselProfiles = {
        // 1. Тяжёлая ПЛ: большой винт, низкие обороты, сильная кавитация.
        {"Sub_Heavy", 7, 150.0f, 0.45f, 300.0f, 3, 0.25f, 25.0f},

        // 2. Быстрая ПЛ: малый винт, высокие обороты, слабая кавитация.
        {"Sub_Fast", 5, 500.0f, 0.15f, 600.0f, 2, 0.15f, 35.0f},

        // 3. Тихая ПЛ: баланс, минимальный шум.
        {"Sub_Stealth", 9, 250.0f, 0.10f, 350.0f, 1, 0.05f, 45.0f},

        // 4. Старая (изношенная) ПЛ: много резонансов, дребезжание.
        {"Sub_Rusty", 6, 200.0f, 0.35f, 250.0f, 3, 0.40f, 20.0f},

        // 5. Средняя ПЛ: золотая середина.
        {"Sub_Medium", 7, 350.0f, 0.25f, 450.0f, 2, 0.20f, 30.0f}
    };

    template<typename Channels>
    static bool writeWavFloat32(const std::string &path,
                                const Channels &channels,
                                int sampleRate) {
        if (channels.empty()) return false;
        const uint16_t numChannels = static_cast<uint16_t>(channels.size());
        const size_t numSamples = channels[0].size();
        for (const auto &ch: channels) {
            if (ch.size() != numSamples) return false;
        }

        std::ofstream f(path, std::ios::binary);
        if (!f) return false;

        const uint32_t dataBytes = static_cast<uint32_t>(numSamples * numChannels * 4);
        const uint32_t fmtChunkSize = 16;
        const uint16_t audioFormat = 3;
        const uint16_t bitsPerSample = 32;
        const uint32_t byteRate = sampleRate * numChannels * (bitsPerSample / 8);
        const uint16_t blockAlign = numChannels * (bitsPerSample / 8);
        const uint32_t riffSize = 4 + (8 + fmtChunkSize) + (8 + dataBytes);

        auto writeU32 = [&](uint32_t v) { f.write(reinterpret_cast<const char *>(&v), 4); };
        auto writeU16 = [&](uint16_t v) { f.write(reinterpret_cast<const char *>(&v), 2); };

        f.write("RIFF", 4);
        writeU32(riffSize);
        f.write("WAVE", 4);
        f.write("fmt ", 4);
        writeU32(fmtChunkSize);
        writeU16(audioFormat);
        writeU16(numChannels);
        writeU32(sampleRate);
        writeU32(byteRate);
        writeU16(blockAlign);
        writeU16(bitsPerSample);
        f.write("data", 4);
        writeU32(dataBytes);

        std::vector<float> frame(numChannels);
        for (size_t s = 0; s < numSamples; ++s) {
            for (uint16_t c = 0; c < numChannels; ++c) {
                frame[c] = channels[c][s];
            }
            f.write(reinterpret_cast<const char *>(frame.data()), numChannels * 4);
        }
        return true;
    }

    // ------------------------------------------------------------

    DatasetGenerator::DatasetGenerator(const UcaGeometry &uca,
                                       const DatasetParams &params,
                                       const DatasetSelection &selection)
        : uca_(uca), p_(params), sel_(selection) {
    }

    std::string DatasetGenerator::makeFileName(int index, const std::string &ext) {
        std::ostringstream oss;
        oss << std::setw(4) << std::setfill('0') << index << ext;
        return oss.str();
    }

    // ------------------------------------------------------------
    //  Создать источник по имени класса.
    //  Подлодки — из g_vesselProfiles (5 профилей), с джиттером RPM/кавитации.
    //  Dolphin — DolphinWhistleSource с разумными параметрами.
    //  OceanNoise — nullptr (океан добавляется отдельно, всегда).
    // ------------------------------------------------------------
    std::unique_ptr<SourceModel>
    DatasetGenerator::makeSource(const std::string &className,
                                 std::mt19937 &rng) const {
        std::uniform_real_distribution<float> propRpmJitter(0.95f, 1.05f);
        std::uniform_real_distribution<float> engRpmJitter(0.95f, 1.05f);
        std::uniform_real_distribution<float> cavJitter(0.9f, 1.1f);

        if (className == "Dolphin") {
            // Диапазоны из ds:: — как в legacy generate().
            std::uniform_real_distribution<float> fMinDist(
                ds::DOLPHIN_WHISTLE_FREQ_MIN_MIN, ds::DOLPHIN_WHISTLE_FREQ_MIN_MAX);
            std::uniform_real_distribution<float> fMaxDist(
                ds::DOLPHIN_WHISTLE_FREQ_MAX_MIN, ds::DOLPHIN_WHISTLE_FREQ_MAX_MAX);

            DolphinWhistleTestParams dp;
            dp.fStartMin = fMinDist(rng);
            dp.fStartMax = dp.fStartMin + 1000.0f;
            dp.fEndMin = fMaxDist(rng) * 0.4f;
            dp.fEndMax = dp.fEndMin + 500.0f;
            dp.phraseCount = 3 + static_cast<int>(rng() % 3);
            dp.fMaxLimit = 6000.0f;
            dp.harm1Db = -20.0f;
            dp.harm2Db = -30.0f;
            dp.harm3Db = -40.0f;
            dp.crackleLevel = 4.0f;
            dp.seed = static_cast<uint32_t>(rng());
            return std::make_unique<DolphinWhistleSource>(dp);
        }

        // Подлодки: ищем профиль по имени.
        for (const auto &profile: g_vesselProfiles) {
            if (profile.name != className) continue;

            PropellerParams pp;
            pp.numBlades = profile.numBlades;
            pp.rpm = profile.rpmProp * propRpmJitter(rng);
            pp.cavitation = profile.cavitation * cavJitter(rng);
            pp.depthM = PROP_DEPTH_M;
            pp.numHarmonics = PROP_NUM_HARMONICS;
            pp.modulationDepth = PROP_MODULATION_DEPTH;
            pp.modulationHz = PROP_MODULATION_HZ;
            pp.snrDb = profile.snrDb;
            pp.seed = static_cast<uint32_t>(rng());

            EngineParams ep;
            ep.rpm = profile.rpmEngine * engRpmJitter(rng);
            ep.numHarmonics = ENG_NUM_HARMONICS;
            ep.numResonances = profile.numResonances;
            ep.mechNoiseLevel = profile.mechNoiseLevel;
            ep.snrDb = profile.snrDb;
            ep.seed = static_cast<uint32_t>(rng());

            return std::make_unique<SubmarineProfileSource>(pp, ep);
        }

        // Неизвестный класс — nullptr (не должно случаться, если sel_ корректен).
        std::cerr << "warning: makeSource: unknown class '" << className << "'\n";
        return nullptr;
    }

    // ------------------------------------------------------------
    //  Случайный набор объектов в файле.
    //
    //  Число объектов: 0..MAX_OBJECTS_PER_FILE, равновероятно
    //  (именно «рандомно», как просил пользователь; не «всегда 3»).
    //
    //  Каждый объект: класс — случайный из РАЗРЕШЁННЫХ (sel_),
    //  азимут — равномерно 0..360°.
    //
    //  Океан НЕ входит в objects (он — фон всегда).
    // ------------------------------------------------------------
    std::vector<GeneratedObject>
    DatasetGenerator::sampleObjects(std::mt19937 &rng) const {
        // Список разрешённых классов.
        std::vector<std::string> allowed;
        if (sel_.profiles) {
            for (const auto &p: g_vesselProfiles)
                allowed.push_back(p.name);
        }
        if (sel_.dolphin)
            allowed.push_back("Dolphin");

        std::vector<GeneratedObject> objs;
        if (allowed.empty()) return objs; // нечего генерировать

        std::uniform_int_distribution<int> countDist(0, MAX_OBJECTS_PER_FILE);
        std::uniform_int_distribution<size_t> classDist(0, allowed.size() - 1);
        std::uniform_real_distribution<float> azDist(0.0f, 359.9f);

        const int n = countDist(rng);
        objs.reserve(static_cast<size_t>(n));

        for (int i = 0; i < n; ++i) {
            GeneratedObject o;
            o.className = allowed[classDist(rng)];
            o.azimuthDeg = azDist(rng);
            objs.push_back(std::move(o));
        }
        return objs;
    }

    // ------------------------------------------------------------
    //  Папка для файла по его objects.
    //    - есть подлодки → папка ПЕРВОГО профиля подлодки;
    //    - только дельфины → "Dolphin";
    //    - пусто → "OceanNoise".
    // ------------------------------------------------------------
    std::string DatasetGenerator::folderForObjects(
        const std::vector<GeneratedObject> &objects) {
        for (const auto &o: objects) {
            if (o.className != "Dolphin")
                return o.className; // первый профиль подлодки
        }
        if (!objects.empty())
            return "Dolphin";
        return "OceanNoise";
    }

    // ------------------------------------------------------------
    //  Сгенерировать ОДИН файл: объекты + океан (всегда).
    //  Возвращает true при успехе.
    // ------------------------------------------------------------
    bool DatasetGenerator::generateOneFile(
        const std::string &wavPath,
        int numSamples,
        std::vector<GeneratedObject> &objects,
        std::mt19937 &rng) const {
        // objects уже заполнены вызывающей стороной (sampleObjects).
        SceneParams sp;
        sp.soundSpeed = SOUND_SPEED_WATER;
        sp.receiverSnrDb = p_.receiverSnrDb;
        sp.noiseSeed = static_cast<uint32_t>(rng());

        fillOceanDefaults(sp.oceanParams);
        sp.oceanEnabled = true;
        sp.oceanParams.level = ds::OCEAN_LEVEL_MIN +
                               (ds::OCEAN_LEVEL_MAX - ds::OCEAN_LEVEL_MIN) *
                               std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
        sp.oceanParams.seed = static_cast<uint32_t>(rng());

        Scene scene;
        scene.setParams(sp);

        for (const auto &o: objects) {
            auto src = makeSource(o.className, rng);
            if (!src) continue;
            src->setAzimuthDeg(o.azimuthDeg);
            scene.addSource(std::move(src));
        }

        std::array<std::vector<float>, NUM_CHANNELS> channels8;
        scene.generate(channels8, numSamples, p_.sampleRate, uca_);

        return writeWavFloat32(wavPath, channels8,
                               static_cast<int>(p_.sampleRate));
    }

    // ------------------------------------------------------------
    //  Основная функция Multi-генерации.
    //
    //  Всего файлов = filesPerClass × (число РАЗРЕШЁННЫХ классов).
    //  Разрешённые классы: 5 профилей (если sel_.profiles) +
    //  Dolphin (если sel_.dolphin). OceanNoise отдельно не считаем —
    //  файлы «только океан» появляются естественно (sampleObjects
    //  вернул пусто) и падают в папку OceanNoise.
    // ------------------------------------------------------------
    int DatasetGenerator::generate() {
        int nClasses = 0;
        if (sel_.profiles) nClasses += static_cast<int>(g_vesselProfiles.size());
        if (sel_.dolphin) nClasses += 1;
        if (nClasses <= 0) {
            std::cerr << "generate: no classes selected (profiles/dolphin off)\n";
            return 0;
        }

        const int totalFiles = p_.filesPerClass * nClasses;

        std::cout << "\n=== Dataset generation (Multi) ===\n";
        std::cout << "  classes:         " << nClasses
                << " (profiles=" << sel_.profiles
                << ", dolphin=" << sel_.dolphin << ")\n";
        std::cout << "  files per class: " << p_.filesPerClass << "\n";
        std::cout << "  total files:     " << totalFiles << "\n";
        std::cout << "  max objects/file:" << MAX_OBJECTS_PER_FILE << "\n";
        std::cout << "  duration:        " << p_.durationSec << " s\n";
        std::cout << "  sample rate:     " << p_.sampleRate << " Hz\n";
        std::cout << "  ocean:           ALWAYS ON\n";
        std::cout << "  output dir:      " << p_.outputDir << "\n\n";

        fs::create_directories(p_.outputDir);

        std::mt19937 rng(p_.masterSeed);
        const int numSamples = static_cast<int>(p_.sampleRate) * p_.durationSec;

        std::vector<std::pair<std::string,
            std::vector<GeneratedObject> > > entries;
        entries.reserve(static_cast<size_t>(totalFiles));

        int created = 0;
        for (int i = 0; i < totalFiles; ++i) {
            std::vector<GeneratedObject> objects = sampleObjects(rng);
            const std::string folder = folderForObjects(objects);
            const fs::path dir = fs::path(p_.outputDir) / folder;
            fs::create_directories(dir);
            const fs::path wavPath = dir / makeFileName(i + 1, ".wav");

            if (!generateOneFile(wavPath.string(), numSamples, objects, rng)) {
                std::cerr << "  [FAIL] " << wavPath << "\n";
                continue;
            }

            std::cout << "  [" << (i + 1) << "/" << totalFiles << "] "
                    << folder << "/" << wavPath.filename().string()
                    << "  objects=" << objects.size();
            for (const auto &o: objects) {
                std::cout << "  (" << o.className
                        << " @ " << std::fixed << std::setprecision(1)
                        << o.azimuthDeg << "\u00b0)";
            }
            std::cout << "\n";

            entries.emplace_back(wavPath.string(), std::move(objects));
            ++created;
        }

        writeLabelsFile(entries);
        writeSchemaFile();

        std::cout << "\nTotal created: " << created << " WAV files.\n";
        std::cout << "Output: " << p_.outputDir << "\n";
        return created;
    }

    void DatasetGenerator::writeSchemaFile() const {
        const fs::path path = fs::path(p_.outputDir) / "_schema.json";
        std::ofstream f(path);
        if (!f) return;

        f << "{\n";
        f <<
                "  \"_description\": \"hydroacoustic dataset (Multi). Each sample = 8-ch float32 WAV + entry in labels.json.\",\n";
        f << "  \"_format_version\": \"3.0-multi\",\n\n";
        f << "  \"class\": \"ML class name: Sub_Heavy | Sub_Fast | Sub_Stealth | Sub_Rusty | Sub_Medium | Dolphin\",\n";
        f << "  \"sources\": \"array of active sources, 0.."
                << MAX_OBJECTS_PER_FILE
                << " items; each = { class, azimuth_deg }. Ocean is ALWAYS present as background, not in sources.\",\n";
        f << "  \"azimuth_deg\": \"source azimuth, degrees 0..359.9 (per source)\",\n";
        f << "  \"sample_rate\": \"WAV sample rate, Hz\",\n";
        f << "  \"duration_sec\": \"sample duration, seconds\",\n";
        f << "  \"num_channels\": \"WAV channel count (= 8)\",\n";
        f << "  \"receiver_snr_db\": \"receiver noise SNR, dB\",\n\n";
        f << "  \"params_Dolphin\": {\n";
        f << "    \"f_start_min\": \"whistle start freq lower bound, Hz\",\n";
        f << "    \"f_start_max\": \"whistle start freq upper bound, Hz\",\n";
        f << "    \"f_end_min\": \"whistle end freq lower bound, Hz\",\n";
        f << "    \"f_end_max\": \"whistle end freq upper bound, Hz\",\n";
        f << "    \"phrase_count\": \"whistle phrases per sample\",\n";
        f << "    \"seed\": \"rng seed\"\n";
        f << "  }\n";
        f << "}\n";
    }

    // ------------------------------------------------------------
    //  labels.json (формат 3.0-multi).
    //
    //  files[] — по одной записи на WAV. У каждой:
    //    file          — относительный путь от dataset/
    //    class         — основной класс (для совместимости, = первому
    //                    объекту или "OceanNoise" если objects пуст)
    //    receiver_snr_db
    //    sources[]     — 0..MAX_OBJECTS_PER_FILE объектов, каждый
    //                    { class, azimuth_deg }
    //
    //  Ocean всегда есть (фон), но в sources[] НЕ входит.
    // ------------------------------------------------------------
    void DatasetGenerator::writeLabelsFile(
        const std::vector<std::pair<std::string,
            std::vector<GeneratedObject> > > &entries) const {
        const fs::path path = fs::path(p_.outputDir) / "labels.json";
        std::ofstream f(path);
        if (!f) {
            std::cerr << "writeLabelsFile: cannot open " << path << "\n";
            return;
        }

        // Нормализуем путь: от dataset/ (без префикса), прямые слэши.
        auto relPath = [&](const std::string &full) -> std::string {
            std::string s = full;
            std::replace(s.begin(), s.end(), '\\', '/');
            const std::string prefix = p_.outputDir + "/";
            if (s.rfind(prefix, 0) == 0)
                s = s.substr(prefix.size());
            return s;
        };

        f << "{\n";
        f << "  \"format\": \"3.0-multi\",\n";
        f << "  \"files\": [\n";

        bool first = true;
        for (const auto &[fullPath, objects]: entries) {
            if (!first) f << ",\n";
            first = false;

            const std::string rel = relPath(fullPath);

            // «Основной» класс — для совместимости со старым Dataset.
            std::string primary = "OceanNoise";
            for (const auto &o: objects) {
                if (o.className != "Dolphin") {
                    primary = o.className;
                    break;
                }
            }
            if (objects.size() > 0 && primary == "OceanNoise")
                primary = "Dolphin";

            f << "    {\n";
            f << "      \"file\": \"" << rel << "\",\n";
            f << "      \"class\": \"" << primary << "\",\n";
            f << "      \"receiver_snr_db\": " << std::setprecision(2)
                    << p_.receiverSnrDb << ",\n";
            f << "      \"sources\": [";
            if (!objects.empty()) {
                f << "\n";
                for (size_t k = 0; k < objects.size(); ++k) {
                    f << "        { \"class\": \"" << objects[k].className
                            << "\", \"azimuth_deg\": " << std::setprecision(2)
                            << objects[k].azimuthDeg << " }";
                    if (k + 1 < objects.size()) f << ",";
                    f << "\n";
                }
                f << "      ";
            }
            f << "]\n";
            f << "    }";
        }

        f << "\n  ]\n";
        f << "}\n";
    }

    // ============================================================
    //  Легаси: одиночная генерация 5 профилей подлодок
    //  (scene_<profile>.wav в CWD). Не используется в Multi-пайплайне.
    // ============================================================
    int DatasetGenerator::generateSingleProfiles(const SceneParams &base,
                                                 int durationSec,
                                                 float azimuthDeg,
                                                 float dolphinAz,
                                                 bool includeDolphin,
                                                 bool mixOcean) {
        if (durationSec <= 0) durationSec = 10;

        const int totalSamples =
                static_cast<int>(p_.sampleRate) * durationSec;

        std::mt19937 rng(p_.masterSeed);

        std::uniform_real_distribution<float> propRpmJitter(0.95f, 1.05f);
        std::uniform_real_distribution<float> engRpmJitter(0.95f, 1.05f);
        std::uniform_real_distribution<float> cavJitter(0.9f, 1.1f);
        std::uniform_real_distribution<float> oceanLevelDist(
            ds::OCEAN_LEVEL_MIN, ds::OCEAN_LEVEL_MAX);

        int created = 0;

        for (const auto &profile: g_vesselProfiles) {
            SceneParams sp = base;
            sp.soundSpeed = SOUND_SPEED_WATER;
            sp.noiseSeed = static_cast<uint32_t>(rng());

            fillOceanDefaults(sp.oceanParams);
            sp.oceanEnabled = mixOcean;
            if (mixOcean)
                sp.oceanParams.level = oceanLevelDist(rng);
            sp.oceanParams.seed = static_cast<uint32_t>(rng());

            PropellerParams pp;
            pp.numBlades = profile.numBlades;
            pp.rpm = profile.rpmProp * propRpmJitter(rng);
            pp.cavitation = profile.cavitation * cavJitter(rng);
            pp.depthM = PROP_DEPTH_M;
            pp.numHarmonics = PROP_NUM_HARMONICS;
            pp.modulationDepth = PROP_MODULATION_DEPTH;
            pp.modulationHz = PROP_MODULATION_HZ;
            pp.snrDb = profile.snrDb;
            pp.seed = static_cast<uint32_t>(rng());

            EngineParams ep;
            ep.rpm = profile.rpmEngine * engRpmJitter(rng);
            ep.numHarmonics = ENG_NUM_HARMONICS;
            ep.numResonances = profile.numResonances;
            ep.mechNoiseLevel = profile.mechNoiseLevel;
            ep.snrDb = profile.snrDb;
            ep.seed = static_cast<uint32_t>(rng());

            Scene scene;
            scene.setParams(sp);
            {
                auto src = std::make_unique<SubmarineProfileSource>(pp, ep);
                src->setAzimuthDeg(azimuthDeg);
                scene.addSource(std::move(src));
            }
            if (includeDolphin) {
                DolphinWhistleTestParams ddp;
                ddp.fStartMin = 2000.0f;
                ddp.fStartMax = 3000.0f;
                ddp.fEndMin = 800.0f;
                ddp.fEndMax = 1200.0f;
                ddp.phraseCount = 4;
                ddp.fMaxLimit = 6000.0f;
                ddp.harm1Db = -20.0f;
                ddp.harm2Db = -30.0f;
                ddp.harm3Db = -40.0f;
                ddp.crackleLevel = 4.0f;
                ddp.seed = static_cast<uint32_t>(rng());
                auto dsrc = std::make_unique<DolphinWhistleSource>(ddp);
                dsrc->setAzimuthDeg(dolphinAz);
                scene.addSource(std::move(dsrc));
            }

            std::array<std::vector<float>, NUM_CHANNELS> ch8;
            scene.generate(ch8, totalSamples, p_.sampleRate, uca_);

            const std::string wavName = "scene_" + profile.name + ".wav";
            if (!writeWavFloat32(wavName, ch8,
                                 static_cast<int>(p_.sampleRate))) {
                std::cerr << "  [FAIL] " << wavName << "\n";
                continue;
            }

            std::cout << "  " << wavName
                    << "  (" << durationSec << " s, az="
                    << std::fixed << std::setprecision(1)
                    << azimuthDeg << "\u00b0)\n";
            ++created;
        }
        return created;
    }
} // namespace hydro
