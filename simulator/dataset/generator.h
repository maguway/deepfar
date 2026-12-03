#pragma once
#include "uca_geometry.h"
#include "scene.h"
#include "source_model.h"

#include <string>
#include <cstdint>
#include <functional>
#include <random>
#include <memory>

namespace hydro {
    // ============================================================
    //  Профиль подводного аппарата (сигнатура).
    // ============================================================
    struct VesselProfile {
        std::string name;

        // --- Винт ---
        int numBlades;
        float rpmProp;
        float cavitation;

        // --- Двигатель ---
        float rpmEngine;
        int numResonances;
        float mechNoiseLevel;

        // --- Общие ---
        float snrDb;
    };

    // ============================================================
    //  Генератор синтетического датасета (Multi).
    //
    //  Один файл = 8-канальный WAV + запись в dataset/labels.json.
    //  В файле — ПРОИЗВОЛЬНОЕ число объектов (0..MAX_OBJECTS_PER_FILE),
    //  каждый объект = (класс, азимут). Океан — ВСЕГДА (фон), не объект.
    //
    //  Структура датасета:
    //    dataset/<ClassName>/<NNNN>.wav   — 8ch float32
    //    dataset/labels.json              — метаданные всех файлов
    //    dataset/_schema.json             — описание формата
    //
    //  Раскладка по папкам:
    //    Подлодки лежат в папке СВОЕГО профиля (Sub_Heavy/...), даже если
    //    в файле их несколько и они разных профилей — файл попадает в
    //    папку ПЕРВОГО по порядку профиля (см. generator.cpp). Это
    //    сохраняет совместимость сканера Dataset (он сканирует папки).
    //    Дельфин без подлодок — Dolphin/. Пусто (только океан) — OceanNoise/.
    //
    //  Директории относительные — считаются от рабочей директории запуска.
    // ============================================================

    // Максимум объектов в одном файле (подлодки + дельфины вместе).
    // Должен совпадать с числом голов азимута в сети (net.h).
    constexpr int MAX_OBJECTS_PER_FILE = 10;

    struct DatasetParams {
        int filesPerClass = 10; // файлов на класс (см. generate() — общий счётчик)
        int durationSec = 2; // длительность сэмпла
        float sampleRate = 10000.0f; // fs
        std::string outputDir = "dataset"; // куда писать
        uint32_t masterSeed = 20260924; // seed рандомизации

        // --- Общие параметры сцены ---
        float receiverSnrDb = 30.0f; // SNR приёмника

        // --- Сколько файлов сгенерировать ВСЕГО ---
        // В Multi нет «файлов на класс»: файл содержит 0..N объектов
        // разных классов. Поэтому задаём общее число файлов.
        // Если filesPerClass > 0, оно используется как «на класс»
        // ТОЛЬКО в legacy-режиме (Single), для совместимости.
        int totalFiles = 1000;

        // --- Легаси-поля Single (не используются в Multi) ---
        // Оставлены, чтобы не ломать старые вызовы/меню.
        bool uniformAzimuth = true;
        float azimuthDeg = 45.0f;
        float dolphinAz = 200.0f;
        bool mixWithOcean = true;
    };

    // Что генерировать. В Multi — «какие классы РАЗРЕШЕНЫ в файлах».
    // Файл может содержать 0..MAX_OBJECTS_PER_FILE объектов из разрешённых
    // классов. Океан — всегда (не переключается).
    struct DatasetSelection {
        bool profiles = true; // разрешить 5 профилей подлодок
        bool dolphin = true; // разрешить Dolphin
        bool ocean = true; // всегда true (фон); оставлено для совместимости

        // Легаси-флаг Single, в Multi игнорируется.
        bool dolphinInProfiles = false;
    };

    // Один объект в файле.
    struct GeneratedObject {
        std::string className; // "Sub_Heavy", ..., "Dolphin"
        float azimuthDeg = 0.0f; // 0..360
    };

    class DatasetGenerator {
    public:
        DatasetGenerator(const UcaGeometry &uca,
                         const DatasetParams &params,
                         const DatasetSelection &selection);

        // Сгенерировать датасет (Multi): totalFiles файлов со случайным
        // числом объектов 0..MAX_OBJECTS_PER_FILE. Пишет labels.json и
        // _schema.json в outputDir. Возвращает число созданных WAV.
        int generate();

        // ============================================================
        //  Легаси: одиночная генерация 5 профилей подлодок в ТЕКУЩУЮ
        //  директорию (scene_<profile>.wav). Оставлено для отладки/меню,
        //  в Multi-пайплайне не используется.
        // ============================================================
        int generateSingleProfiles(const SceneParams &base,
                                   int durationSec,
                                   float azimuthDeg,
                                   float dolphinAz,
                                   bool includeDolphin,
                                   bool mixOcean);

    private:
        const UcaGeometry &uca_;
        DatasetParams p_;
        DatasetSelection sel_;

        // Сгенерировать ОДИН файл: случайное число объектов, случайные
        // азимуты, океан всегда. Заполняет objects и пишет WAV.
        // Возвращает true при успехе.
        bool generateOneFile(const std::string &wavPath,
                             int numSamples,
                             std::vector<GeneratedObject> &objects,
                             std::mt19937 &rng) const;

        // Выбрать случайный набор объектов (класс + азимут) по sel_.
        // Возвращает 0..MAX_OBJECTS_PER_FILE объектов.
        std::vector<GeneratedObject> sampleObjects(std::mt19937 &rng) const;

        // Создать источник по имени класса. Для "Dolphin" — дельфин.
        // Для "OceanNoise" — nullptr (океан всегда отдельно).
        std::unique_ptr<SourceModel> makeSource(const std::string &className,
                                                std::mt19937 &rng) const;

        // Определить папку для файла по его objects:
        //   - есть подлодки → папка первого профиля подлодки;
        //   - только дельфины → "Dolphin";
        //   - пусто → "OceanNoise".
        static std::string folderForObjects(
            const std::vector<GeneratedObject> &objects);

        void writeLabelsFile(
            const std::vector<std::pair<std::string,
                std::vector<GeneratedObject> > > &entries) const;

        void writeSchemaFile() const;

        static std::string makeFileName(int index, const std::string &ext);
    };
} // namespace hydro
