/**
 * Metal GPU cross-section dispatch interface for OpenMC.
 *
 * Provides GPU-accelerated XS lookups on Apple Silicon via Metal compute
 * shaders. When OPENMC_METAL_ENABLED is not defined, all functions are
 * no-ops (see metal_xs_dispatch_stub.cpp).
 *
 * Usage:
 *   1. Call metal::init() after nuclear data is loaded
 *   2. Call metal::upload_all_nuclides() to transfer XS data to GPU
 *   3. Call metal::dispatch_xs_batch() from the event loop
 *   4. Call metal::cleanup() before exit
 *
 * Copyright (c) 2026 Thorium Atomics Inc. All rights reserved.
 * CONFIDENTIAL — Patent-pending technology.
 */

#ifndef OPENMC_METAL_XS_DISPATCH_H
#define OPENMC_METAL_XS_DISPATCH_H

namespace openmc {
namespace metal {

//! Check if Metal GPU acceleration is available and initialized
bool is_available();

//! Initialize Metal device, compile shaders, allocate persistent buffers.
//! \return 0 on success, -1 on failure
int init();

//! Upload a single nuclide's energy grid and XS data to GPU shared memory.
//! \param i_nuclide  Index in data::nuclides
//! \param i_temp     Temperature index (typically 0 for nearest-temp)
void upload_nuclide(int i_nuclide, int i_temp);

//! Upload all nuclides in data::nuclides to GPU.
void upload_all_nuclides();

//! Dispatch a batch of XS lookups to the Metal GPU.
//!
//! Each lookup specifies a nuclide index and particle energy. The GPU
//! performs log-grid pre-indexed binary search + 5-channel interpolation.
//!
//! \param n_lookups       Number of lookups in the batch
//! \param nuclide_ids     Nuclide index for each lookup [n_lookups]
//! \param energies        Particle energy (eV) for each lookup [n_lookups]
//! \param i_log_unions    Union log-grid index for each lookup [n_lookups]
//! \param total           Output: total XS (barns) [n_lookups]
//! \param absorption      Output: absorption XS [n_lookups]
//! \param fission         Output: fission XS [n_lookups]
//! \param nu_fission      Output: nu*fission XS [n_lookups]
//! \param photon_prod     Output: photon production XS [n_lookups]
//! \param index_grid      Output: energy grid index for cache [n_lookups]
//! \param interp_factor   Output: interpolation factor for cache [n_lookups]
//! \return 0 on success, -1 on failure
int dispatch_xs_batch(int n_lookups, const int* nuclide_ids,
  const double* energies, const int* i_log_unions,
  double* total, double* absorption, double* fission,
  double* nu_fission, double* photon_prod,
  int* index_grid, double* interp_factor);

//! Release all GPU resources.
void cleanup();

} // namespace metal
} // namespace openmc

#endif // OPENMC_METAL_XS_DISPATCH_H
