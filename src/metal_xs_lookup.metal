/**
 * Metal Compute Shader: Cross-Section Lookup for OpenMC Event-Based Transport
 *
 * Performs the hot path of Nuclide::calculate_xs() on Apple GPU:
 *   1. Log-grid pre-index to narrow search window (O(1))
 *   2. Binary search within window (O(log ~500))
 *   3. Linear-linear interpolation of 5 reaction channels
 *
 * Key differences from Phase 2/3 research shader:
 *   - Uses natural log (matching OpenMC's std::log) not log10
 *   - Outputs index_grid and interp_factor for downstream physics
 *   - 5 channels: total, absorption, fission, nu_fission, photon_prod
 *   - Handles equal-energy-point edge case (if grid[idx] == grid[idx+1])
 *
 * Compatible with all Apple Silicon: M1 through M5+ families.
 * Metal Shading Language 3.0.
 *
 * Copyright (c) 2026 Thorium Atomics Inc. All rights reserved.
 * CONFIDENTIAL — Patent-pending technology.
 */

#include <metal_stdlib>
using namespace metal;

// Number of XS reaction channels (total, absorption, fission, nu_fission, photon_prod)
constant int N_CHANNELS = 5;

/**
 * Binary search: find index i such that grid[i] <= target < grid[i+1]
 * Searches within [lo, hi) range (narrowed by log-grid pre-index)
 */
inline int binary_search_xs(device const float* grid, float target,
                            int lo, int hi) {
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (grid[mid] <= target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/**
 * Main XS lookup kernel for OpenMC integration.
 *
 * Each thread handles one (particle, nuclide) lookup.
 *
 * Inputs:
 *   particle_energies[batch_size]: energy of each particle (eV), FP32
 *   energy_grid[n_grid]:          sorted energy grid points for this nuclide
 *   xs_data[n_grid * 5]:          XS values (5 channels per grid point)
 *   grid_index[n_log_bins + 1]:   OpenMC per-nuclide log pre-index grid
 *   i_log_unions[batch_size]:     union log-grid index per particle
 *   n_grid:                       number of energy grid points
 *
 * Outputs:
 *   results[batch_size * 5]:      interpolated XS (5 channels per particle)
 *   out_index_grid[batch_size]:   grid index for NuclideMicroXS cache
 *   out_interp_factor[batch_size]: interpolation factor for cache
 */
kernel void xs_lookup_openmc(
    device const float* particle_energies [[buffer(0)]],
    device const float* energy_grid       [[buffer(1)]],
    device const float* xs_data           [[buffer(2)]],
    device const int*   grid_index        [[buffer(3)]],
    device const int*   i_log_unions      [[buffer(4)]],
    device float*       results           [[buffer(5)]],
    device int*         out_index_grid    [[buffer(6)]],
    device float*       out_interp_factor [[buffer(7)]],
    constant int&       n_grid            [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    float E = particle_energies[tid];
    int i_log_union = i_log_unions[tid];

    int i_grid;

    // Handle energy below/above grid bounds
    if (E <= energy_grid[0]) {
        i_grid = 0;
        float f = 0.0f;
        out_index_grid[tid] = i_grid;
        out_interp_factor[tid] = f;
        for (int c = 0; c < N_CHANNELS; c++) {
            results[tid * N_CHANNELS + c] = xs_data[c];
        }
        return;
    }
    if (E >= energy_grid[n_grid - 1]) {
        i_grid = n_grid - 2;
        float f = 1.0f;
        out_index_grid[tid] = i_grid;
        out_interp_factor[tid] = f;
        for (int c = 0; c < N_CHANNELS; c++) {
            results[tid * N_CHANNELS + c] = xs_data[(n_grid - 1) * N_CHANNELS + c];
        }
        return;
    }

    // Use OpenMC's per-nuclide grid_index for pre-indexing
    // grid_index maps from union log-grid bins to nuclide grid indices
    int i_low = grid_index[i_log_union];
    int i_high = grid_index[i_log_union + 1] + 1;
    i_high = min(i_high, n_grid - 1);

    // Binary search within pre-indexed window
    i_grid = binary_search_xs(energy_grid, E, i_low, i_high);

    // Handle rare case where two energy points are identical
    if (energy_grid[i_grid] == energy_grid[i_grid + 1])
        i_grid++;

    // Calculate interpolation factor
    float E_lo = energy_grid[i_grid];
    float E_hi = energy_grid[i_grid + 1];
    float f = (E - E_lo) / (E_hi - E_lo);

    out_index_grid[tid] = i_grid;
    out_interp_factor[tid] = f;

    // Linear-linear interpolation of all 5 channels
    for (int c = 0; c < N_CHANNELS; c++) {
        float xs_lo = xs_data[i_grid * N_CHANNELS + c];
        float xs_hi = xs_data[(i_grid + 1) * N_CHANNELS + c];
        results[tid * N_CHANNELS + c] = xs_lo + f * (xs_hi - xs_lo);
    }
}
