#include "hungarian.h"

#include <cmath>
#include <vector>

namespace deepfar {
    // Венгерский алгоритм (Kuhn-Munkres, вариант с потенциалами) для
    // прямоугольной матрицы a: n строк («работники», головы модели)
    // x m столбцов («задачи», объекты), n >= m.
    //
    // ВАЖНО. Классический алгоритм с потенциалами рассчитан на «строк <= столбцов»:
    // он по очереди добавляет СТРОКИ и для каждой ищет свободный СТОЛБЕЦ.
    // Прежняя версия добавляла n строк при m < n столбцов: на (m+1)-й строке
    // свободные столбцы кончались, поиск увеличивающего пути не находил
    // продолжения (delta = INF, j1 = 0) и цикл do..while крутился вечно.
    // Работала она только при n == m.
    //
    // Поэтому решаем ТРАНСПОНИРОВАННУЮ задачу: строки = задачи (m),
    // столбцы = работники (n), m <= n. Контракт функции не меняется:
    // assignment[j] = i — какой работник i назначен на задачу j.
    // Нечисловые стоимости (NaN/Inf) заменяются большим конечным числом,
    // а если шаг не может продвинуться, возвращается «нет назначений» (-1)
    // вместо бесконечного цикла.
    std::vector<int> hungarianSolve(
        const std::vector<std::vector<double> > &a) {
        const int n = static_cast<int>(a.size()); // работники
        if (n == 0) return {};
        const int m = static_cast<int>(a[0].size()); // задачи
        if (m == 0 || n < m) return {};

        const double INF = 1e18;

        // Транспонированная стоимость: t[r][c] = a[c][r],
        // r = задача (0..m-1), c = работник (0..n-1).
        auto cost = [&](int r, int c) {
            const double v = a[c][r];
            return std::isfinite(v) ? v : 1e9;
        };

        std::vector<double> u(m + 1, 0.0), v(n + 1, 0.0);
        std::vector<int> p(n + 1, 0), way(n + 1, 0);

        for (int i = 1; i <= m; ++i) {
            p[0] = i;
            int j0 = 0;
            std::vector<double> minv(n + 1, INF);
            std::vector<char> used(n + 1, 0);

            do {
                used[j0] = 1;
                const int i0 = p[j0];
                double delta = INF;
                int j1 = 0;

                for (int j = 1; j <= n; ++j) {
                    if (used[j]) continue;
                    const double cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }

                if (j1 == 0) return std::vector<int>(m, -1); // защита от зацикливания

                for (int j = 0; j <= n; ++j) {
                    if (used[j]) {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    } else {
                        minv[j] -= delta;
                    }
                }

                j0 = j1;
            } while (p[j0] != 0);

            do {
                const int j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
            } while (j0 != 0);
        }

        // p[j] = r (1-based задача) для работника j (1-based).
        std::vector<int> assignment(m, -1);
        for (int j = 1; j <= n; ++j) {
            if (p[j] != 0)
                assignment[p[j] - 1] = j - 1;
        }
        return assignment;
    }
} // namespace deepfar
