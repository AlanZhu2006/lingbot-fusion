// Track B trilinear field evaluation and first supported entry crossing.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>

extern "C" void cast(int nrays, const double *origin, const double *rays,
                     double h, double near, double far, int ntiles,
                     const int64_t *keys, const int64_t *ids,
                     const double *const *slabs, double *out, int bisections) {
    std::unordered_map<int64_t, int64_t> tiles;
    tiles.reserve(ntiles);
    for (int i = 0; i < ntiles; ++i) {
        tiles.emplace(keys[i], ids[i]);
    }
    constexpr int64_t tile_mask = ~((7LL << 40) | (7LL << 20) | 7LL);
    const double step = h / 2;
    // np.arange stores its increment after adding the requested step to near.
    const double increment = (near + step) - near;
    const int samples = static_cast<int>(std::ceil((far + 1e-9 - near) / step));

    for (int k = 0; k < nrays; ++k) {
        auto value = [&](double distance, bool &supported) {
            int64_t base[3];
            double u[3];
            for (int j = 0; j < 3; ++j) {
                double coordinate = (origin[j] + distance * rays[3*k+j]) / h;
                double cell = std::floor(coordinate);
                base[j] = static_cast<int64_t>(cell) + (1 << 19);
                u[j] = coordinate - cell;
            }
            double f = 0;
            supported = true;
            for (int corner = 0; corner < 8; ++corner) {
                int x = corner & 1, y = (corner >> 1) & 1, z = (corner >> 2) & 1;
                int64_t key = ((base[0]+x) << 40) | ((base[1]+y) << 20) | (base[2]+z);
                auto it = tiles.find(key & tile_mask);
                if (it == tiles.end()) {
                    supported = false;
                    continue;
                }
                int id = it->second;
                int offset = (id % 128) * 512 + ((base[0]+x) & 7) * 64
                           + ((base[1]+y) & 7) * 8 + ((base[2]+z) & 7);
                const double *vertex = slabs[id / 128] + 2 * offset;
                if (!vertex[1]) {
                    supported = false;
                    continue;
                }
                double weight = (x ? u[0] : 1-u[0]) * (y ? u[1] : 1-u[1])
                              * (z ? u[2] : 1-u[2]);
                f += weight * (vertex[0] / std::max(vertex[1], 1e-12));
            }
            return f;
        };

        out[k] = std::numeric_limits<double>::quiet_NaN();
        bool prev_supported = false;
        double prev_value = 0, prev_distance = near;
        for (int j = 0; j < samples; ++j) {
            double distance = near + j * increment;
            bool supported;
            double f = value(distance, supported);
            if (prev_supported && supported && prev_value > 0 && f <= 0) {
                double lo = prev_distance, hi = distance;
                for (int i = 0; i < bisections; ++i) {
                    double mid = (lo + hi) * 0.5;
                    if (value(mid, supported) > 0) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                out[k] = 0.5 * (lo + hi);
                break;
            }
            prev_supported = supported;
            prev_value = f;
            prev_distance = distance;
        }
    }
}
