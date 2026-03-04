/**
 * Stub implementation of Metal XS dispatch for non-macOS builds.
 *
 * When OPENMC_METAL_ENABLED is not defined, all Metal functions are no-ops.
 * This allows the rest of the codebase to use #ifdef OPENMC_METAL_ENABLED
 * guards without linking issues.
 *
 * Copyright (c) 2026 Thorium Atomics Inc. All rights reserved.
 * CONFIDENTIAL — Patent-pending technology.
 */

#include "openmc/metal_xs_dispatch.h"

#ifndef OPENMC_METAL_ENABLED

namespace openmc {
namespace metal {

bool is_available() { return false; }
int init() { return -1; }
void upload_nuclide(int /*i_nuclide*/, int /*i_temp*/) {}
void upload_all_nuclides() {}
int dispatch_xs_batch(int /*n_lookups*/, const int* /*nuclide_ids*/,
  const double* /*energies*/, const int* /*i_log_unions*/,
  double* /*total*/, double* /*absorption*/, double* /*fission*/,
  double* /*nu_fission*/, double* /*photon_prod*/,
  int* /*index_grid*/, double* /*interp_factor*/)
{
  return -1;
}
void cleanup() {}

} // namespace metal
} // namespace openmc

#endif // !OPENMC_METAL_ENABLED
