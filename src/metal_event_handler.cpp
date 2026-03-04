/**
 * Metal GPU event handler for XS calculation in event-based transport.
 *
 * Provides process_calculate_xs_events_metal() which batches particle XS
 * lookups for GPU dispatch via the Metal compute pipeline.
 *
 * Copyright (c) 2026 Thorium Atomics Inc. All rights reserved.
 * CONFIDENTIAL — Patent-pending technology.
 */

#include "openmc/metal_xs_dispatch.h"

#ifdef OPENMC_METAL_ENABLED

#include "openmc/constants.h"
#include "openmc/event.h"
#include "openmc/geometry.h"
#include "openmc/material.h"
#include "openmc/mgxs_interface.h"
#include "openmc/nuclide.h"
#include "openmc/particle.h"
#include "openmc/random_lcg.h"
#include "openmc/settings.h"
#include "openmc/simulation.h"
#include "openmc/thermal.h"
#include "openmc/track_output.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace openmc {

// Minimum batch size to justify GPU dispatch overhead (~0.3ms per dispatch)
constexpr int64_t MIN_GPU_BATCH = 1024;

//! GPU-accelerated XS calculation for an event queue.
//!
//! Strategy:
//!   1. Run particle preamble (cell lookup, pre-collision state) — OpenMP
//!   2. For each particle, for each nuclide in its material:
//!      - Check cache → skip if valid
//!      - Check multipole → mark for CPU fallback
//!      - Otherwise add to GPU work list
//!   3. Sort work list by nuclide for batched dispatch
//!   4. GPU dispatch per nuclide: grid search + 5-channel interpolation
//!   5. CPU fallback for multipole particles
//!   6. CPU post-processing: S(a,b), URR, depletion, macroscopic accumulation
void process_calculate_xs_events_metal(
  SharedArray<EventQueueItem>& queue, int64_t adv_offset)
{
  const int64_t n = queue.size();

  // ── Phase 1: Particle preamble (same as event_calculate_xs() preamble) ──
  // Store pre-collision state and find cells for all particles
#pragma omp parallel for schedule(runtime)
  for (int64_t i = 0; i < n; i++) {
    Particle& p = simulation::particles[queue[i].idx];

    // Set the random number stream
    p.stream() = STREAM_TRACKING;

    // Store pre-collision particle properties
    p.wgt_last() = p.wgt();
    p.E_last() = p.E();
    p.u_last() = p.u();
    p.r_last() = p.r();
    p.time_last() = p.time();

    // Reset event variables
    p.event() = TallyEvent::KILL;
    p.event_nuclide() = NUCLIDE_NONE;
    p.event_mt() = REACTION_NONE;

    // Cell lookup if needed
    if (p.lowest_coord().cell() == C_NONE) {
      if (!exhaustive_find_cell(p)) {
        p.mark_as_lost(
          "Could not find the cell containing particle " +
          std::to_string(p.id()));
        continue;
      }
      if (p.cell_born() == C_NONE)
        p.cell_born() = p.lowest_coord().cell();
      for (int j = 0; j < p.n_coord(); ++j)
        p.cell_last(j) = p.coord(j).cell();
      p.n_coord_last() = p.n_coord();
    }

    if (p.write_track())
      write_particle_track(p);
    if (settings::check_overlaps)
      check_cell_overlap(p);
  }

  // ── Phase 2: Build GPU work list ──────────────────────────────────────

  struct GPUWorkItem {
    int64_t particle_queue_idx; // index in queue
    int     i_nuclide;          // index in data::nuclides
    int     mat_nuclide_idx;    // index within material's nuclide list
    double  energy;             // particle energy
    int     i_log_union;        // union log-grid index
    int     i_sab;              // S(a,b) table index
    double  sab_frac;           // S(a,b) fraction
  };

  // Pre-allocate assuming ~5 nuclides per material on average
  std::vector<GPUWorkItem> gpu_work;
  gpu_work.reserve(n * 5);

  // Track particles that need CPU fallback (multipole, void, photon, etc.)
  std::vector<int64_t> cpu_fallback;

  for (int64_t i = 0; i < n; i++) {
    Particle& p = simulation::particles[queue[i].idx];

    if (!p.alive()) continue;

    // Skip void materials — no XS needed
    if (p.material() == MATERIAL_VOID) {
      // Still need to go to advance queue
      continue;
    }

    // Only handle CE neutrons on GPU
    if (!settings::run_CE || p.type() != ParticleType::neutron) {
      cpu_fallback.push_back(i);
      continue;
    }

    // Check if material changed (optimization: skip if cached)
    if (p.material() == p.material_last() &&
        p.sqrtkT() == p.sqrtkT_last() &&
        p.density_mult() == p.density_mult_last()) {
      // XS already cached from previous event — skip
      continue;
    }

    const auto& mat = *model::materials[p.material()];

    // Compute union log-grid index
    int neutron = static_cast<int>(ParticleType::neutron);
    int i_log_union = static_cast<int>(
      std::log(p.E() / data::energy_min[neutron]) / simulation::log_spacing);

    // Determine S(a,b) tables for this material
    bool check_sab = (mat.thermal_tables_.size() > 0);
    int j_sab = 0;

    for (int mi = 0; mi < static_cast<int>(mat.nuclide_.size()); ++mi) {
      int i_nuclide = mat.nuclide_[mi];

      // Check S(a,b) for this nuclide position
      int i_sab = C_NONE;
      double sab_frac = 0.0;
      if (check_sab && j_sab < static_cast<int>(mat.thermal_tables_.size())) {
        const auto& sab = mat.thermal_tables_[j_sab];
        if (mi == sab.index_nuclide) {
          i_sab = sab.index_table;
          sab_frac = sab.fraction;
          if (p.E() > data::thermal_scatt[i_sab]->energy_max_)
            i_sab = C_NONE;
          ++j_sab;
        }
      }

      // Check XS cache validity
      auto& micro = p.neutron_xs(i_nuclide);
      if (p.E() == micro.last_E && p.sqrtkT() == micro.last_sqrtkT &&
          i_sab == micro.index_sab && sab_frac == micro.sab_frac) {
        // Cache hit — skip this nuclide
        continue;
      }

      // Check multipole — these require CPU fallback
      auto& nuc = *data::nuclides[i_nuclide];
      if (nuc.multipole_ &&
          p.E() >= nuc.multipole_->E_min_ &&
          p.E() <= nuc.multipole_->E_max_) {
        // Multipole range — use CPU path
        nuc.calculate_xs(i_sab, i_log_union, sab_frac, p);
        continue;
      }

      gpu_work.push_back({i, i_nuclide, mi, p.E(), i_log_union, i_sab,
                          sab_frac});
    }
  }

  // ── Phase 3: Sort work list by nuclide for batched dispatch ───────────
  std::sort(gpu_work.begin(), gpu_work.end(),
    [](const GPUWorkItem& a, const GPUWorkItem& b) {
      return a.i_nuclide < b.i_nuclide;
    });

  // ── Phase 4: GPU dispatch per nuclide ─────────────────────────────────
  if (!gpu_work.empty() && metal::is_available()) {
    // Process in batches grouped by nuclide
    size_t batch_start = 0;
    while (batch_start < gpu_work.size()) {
      int current_nuclide = gpu_work[batch_start].i_nuclide;

      // Find end of this nuclide's batch
      size_t batch_end = batch_start + 1;
      while (batch_end < gpu_work.size() &&
             gpu_work[batch_end].i_nuclide == current_nuclide) {
        ++batch_end;
      }

      int batch_size = static_cast<int>(batch_end - batch_start);

      // Prepare input arrays
      std::vector<int> nuclide_ids(batch_size, current_nuclide);
      std::vector<double> energies(batch_size);
      std::vector<int> log_unions(batch_size);
      std::vector<double> out_total(batch_size);
      std::vector<double> out_absorption(batch_size);
      std::vector<double> out_fission(batch_size);
      std::vector<double> out_nu_fission(batch_size);
      std::vector<double> out_photon_prod(batch_size);
      std::vector<int> out_index_grid(batch_size);
      std::vector<double> out_interp_factor(batch_size);

      for (int k = 0; k < batch_size; ++k) {
        energies[k] = gpu_work[batch_start + k].energy;
        log_unions[k] = gpu_work[batch_start + k].i_log_union;
      }

      int status = metal::dispatch_xs_batch(
        batch_size, nuclide_ids.data(), energies.data(), log_unions.data(),
        out_total.data(), out_absorption.data(), out_fission.data(),
        out_nu_fission.data(), out_photon_prod.data(),
        out_index_grid.data(), out_interp_factor.data());

      if (status == 0) {
        // Write GPU results to particle XS caches
        auto& nuc = *data::nuclides[current_nuclide];
        for (int k = 0; k < batch_size; ++k) {
          const auto& wi = gpu_work[batch_start + k];
          Particle& p = simulation::particles[queue[wi.particle_queue_idx].idx];
          auto& micro = p.neutron_xs(wi.i_nuclide);

          // Write interpolated XS values (GPU computed)
          micro.total = out_total[k];
          micro.absorption = out_absorption[k];
          micro.fission = nuc.fissionable_ ? out_fission[k] : 0.0;
          micro.nu_fission = nuc.fissionable_ ? out_nu_fission[k] : 0.0;
          micro.photon_prod = out_photon_prod[k];

          // Write grid indices for downstream physics
          // Temperature index: use nearest (GPU only handles single temp)
          double kT = p.sqrtkT() * p.sqrtkT();
          int i_temp = 0;
          double max_diff = INFTY;
          for (int t = 0; t < static_cast<int>(nuc.kTs_.size()); ++t) {
            double diff = std::abs(nuc.kTs_[t] - kT);
            if (diff < max_diff) {
              i_temp = t;
              max_diff = diff;
            }
          }
          micro.index_temp = i_temp;
          micro.index_grid = out_index_grid[k];
          micro.interp_factor = out_interp_factor[k];

          // Initialize sab/urr fields
          micro.elastic = CACHE_INVALID;
          micro.thermal = 0.0;
          micro.thermal_elastic = 0.0;
          micro.index_sab = C_NONE;
          micro.sab_frac = 0.0;
          micro.use_ptable = false;

          // Depletion reactions — must be done on CPU
          if (simulation::need_depletion_rx) {
            int i_grid = micro.index_grid;
            double f = micro.interp_factor;
            const auto& xs_data = nuc.xs_[i_temp];
            for (double& xs_i : micro.reaction)
              xs_i = 0.0;
            for (int j = 0; j < static_cast<int>(DEPLETION_RX.size()); ++j) {
              int i_rx = nuc.reaction_index_[DEPLETION_RX[j]];
              if (i_rx >= 0) {
                const auto& rx = nuc.reactions_[i_rx];
                const auto& rx_xs = rx->xs_[i_temp].value;
                if (j == 0) {
                  micro.reaction[0] =
                    (1.0 - f) * rx_xs[i_grid] + f * rx_xs[i_grid + 1];
                  continue;
                }
                int threshold = rx->xs_[i_temp].threshold;
                if (i_grid >= threshold) {
                  micro.reaction[j] =
                    (1.0 - f) * rx_xs[i_grid - threshold] +
                    f * rx_xs[i_grid - threshold + 1];
                } else if (j >= 3) {
                  break;
                }
              }
            }
          }

          // S(a,b) correction
          if (wi.i_sab >= 0)
            nuc.calculate_sab_xs(wi.i_sab, wi.sab_frac, p);

          // URR probability tables
          if (settings::urr_ptables_on && nuc.urr_present_) {
            if (nuc.urr_data_[micro.index_temp].energy_in_bounds(p.E()))
              nuc.calculate_urr_xs(micro.index_temp, p);
          }

          micro.last_E = p.E();
          micro.last_sqrtkT = p.sqrtkT();
        }
      } else {
        // GPU dispatch failed — fall back to CPU for this batch
        for (int k = 0; k < batch_size; ++k) {
          const auto& wi = gpu_work[batch_start + k];
          Particle& p = simulation::particles[queue[wi.particle_queue_idx].idx];
          data::nuclides[wi.i_nuclide]->calculate_xs(
            wi.i_sab, wi.i_log_union, wi.sab_frac, p);
        }
      }

      batch_start = batch_end;
    }
  } else if (!gpu_work.empty()) {
    // Metal not available — fall back to CPU
    for (const auto& wi : gpu_work) {
      Particle& p = simulation::particles[queue[wi.particle_queue_idx].idx];
      data::nuclides[wi.i_nuclide]->calculate_xs(
        wi.i_sab, wi.i_log_union, wi.sab_frac, p);
    }
  }

  // ── Phase 5: CPU fallback for non-CE / photon particles ───────────────
  for (int64_t idx : cpu_fallback) {
    Particle& p = simulation::particles[queue[idx].idx];
    if (p.material() != MATERIAL_VOID) {
      if (settings::run_CE) {
        model::materials[p.material()]->calculate_xs(p);
      } else {
        data::mg.macro_xs_[p.material()].calculate_xs(p);
      }
    }
  }

  // ── Phase 6: Accumulate macroscopic XS for GPU-processed particles ────
  // For particles that went through GPU path, we need to accumulate
  // macroscopic XS from the individual nuclide results
  // This is handled by calling material->calculate_xs which will
  // find cache hits for all nuclides we already computed above
#pragma omp parallel for schedule(runtime)
  for (int64_t i = 0; i < n; i++) {
    Particle& p = simulation::particles[queue[i].idx];
    if (!p.alive()) {
      simulation::advance_particle_queue[adv_offset + i] = queue[i];
      continue;
    }

    // For CE neutrons where material changed: accumulate macroscopic XS
    // All individual nuclide XS are now cached, so this will hit cache
    if (p.material() != MATERIAL_VOID &&
        (p.material() != p.material_last() ||
         p.sqrtkT() != p.sqrtkT_last() ||
         p.density_mult() != p.density_mult_last())) {
      if (settings::run_CE) {
        model::materials[p.material()]->calculate_xs(p);
      } else {
        data::mg.macro_xs_[p.material()].calculate_xs(p);
      }
    }

    simulation::advance_particle_queue[adv_offset + i] = queue[i];
  }
}

} // namespace openmc

#endif // OPENMC_METAL_ENABLED
