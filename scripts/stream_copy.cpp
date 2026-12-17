// STREAM-style copy. Count one read and one write per double, excluding write allocation.
#include <algorithm>
#include <cstdio>
#include <omp.h>
#include <vector>

int main() {
    constexpr int count = 16 * 1024 * 1024;
    std::vector<double> source(count), dest(count);
    for (int i = 0; i < count; ++i) source[i] = i;
    std::vector<double> rates;
    for (int trial = 0; trial < 12; ++trial) {
        const double start = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < count; ++i) dest[i] = source[i];
        const double elapsed = omp_get_wtime() - start;
        if (trial >= 3) rates.push_back(2.0 * count * sizeof(double) / elapsed / 1e9);
        if (dest != source) return 1;
    }
    std::sort(rates.begin(), rates.end());
    std::printf("{\"copy_gbps\":%.6f,\"threads\":%d,\"bytes_per_array\":%zu,\"trials\":%zu}\n",
                rates[rates.size() / 2], omp_get_max_threads(), count * sizeof(double), rates.size());
}
