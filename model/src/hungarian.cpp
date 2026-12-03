#include "hungarian.h"

#include <algorithm>
#include <limits>

namespace deepfar {
    // Классический венгерский алгоритм (Kuhn-Munkres) для
    // прямоугольной матрицы n x m, n >= m.
    //
    // Идея:
    //   - потенциалы u[i] (для строк), v[j] (для столбцов);
    //   - паросочетание p[j] = i (столбец j -> строка i) и way[j];
    //   - для каждой строки запускаем augmenting path (bfs по столбцам);
    //   - после n итераций p[] содержит назначение.
    //
    // Для n >= m: строк больше, чем столбцов, поэтому каждая
    // итерация добавляет одну строку и пытается назначить её
    // на свободный столбец через augmenting path.
    std::vector<int> hungarianSolve(
        const std::vector<std::vector<double> > &a) {
        const int n = static_cast<int>(a.size());
        if (n == 0) return {};
        const int m = static_cast<int>(a[0].size());
        if (m == 0 || n < m) return {};

        const double INF = std::numeric_limits<double>::infinity();

        std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0);
        std::vector<int> p(m + 1, 0), way(m + 1, 0);

        for (int i = 1; i <= n; ++i) {
            p[0] = i;
            int j0 = 0;
            std::vector<double> minv(m + 1, INF);
            std::vector<char> used(m + 1, false);

            do {
                used[j0] = true;
                const int i0 = p[j0];
                double delta = INF;
                int j1 = 0;

                for (int j = 1; j <= m; ++j) {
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

                for (int j = 0; j <= m; ++j) {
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

        // p[j] = i (1-based) -> assignment[j-1] = i-1 (0-based).
        std::vector<int> assignment(m, -1);
        for (int j = 1; j <= m; ++j) {
            if (p[j] != 0)
                assignment[j - 1] = p[j] - 1;
        }
        return assignment;
    }
} // namespace deepfar
