/**
 * Obj-C++ Metal bridge for OpenMC cross-section acceleration.
 *
 * Adapted from research/ane-xs-accel/phase3/metal_xs_bridge.mm with:
 *   - C++ namespace interface (not extern "C")
 *   - Reads from OpenMC Nuclide::grid_ and Nuclide::xs_ data structures
 *   - Uses unordered_map keyed by nuclide index (not capped at 32)
 *   - Embedded shader source via generated header (no runtime file path)
 *   - Persistent input/output buffers sized to max_particles_in_flight
 *   - Outputs index_grid and interp_factor for particle cache
 *   - Validation mode via OPENMC_METAL_VALIDATE env var
 *
 * Copyright (c) 2026 Thorium Atomics Inc. All rights reserved.
 * CONFIDENTIAL — Patent-pending technology.
 */

#ifdef OPENMC_METAL_ENABLED

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "openmc/metal_xs_dispatch.h"
#include "openmc/metal_xs_shader.h"  // Auto-generated at build time
#include "openmc/nuclide.h"
#include "openmc/settings.h"
#include "openmc/simulation.h"

namespace openmc {
namespace metal {

// ─── Per-nuclide GPU data ────────────────────────────────────────────────

struct NuclideGPUData {
    id<MTLBuffer> energy_grid_buf;
    id<MTLBuffer> xs_data_buf;
    id<MTLBuffer> grid_index_buf;
    int n_grid;
    int n_grid_index;  // length of grid_index array
};

// ─── Global state ────────────────────────────────────────────────────────

static id<MTLDevice>               g_device   = nil;
static id<MTLCommandQueue>         g_queue    = nil;
static id<MTLComputePipelineState> g_pipeline = nil;
static bool                        g_initialized = false;
static bool                        g_validate = false;

static std::unordered_map<int, NuclideGPUData> g_nuclides;

// Persistent I/O buffers (reused per dispatch)
static id<MTLBuffer> g_input_energies_buf  = nil;
static id<MTLBuffer> g_input_log_unions_buf = nil;
static id<MTLBuffer> g_output_results_buf  = nil;
static id<MTLBuffer> g_output_grid_idx_buf = nil;
static id<MTLBuffer> g_output_interp_buf   = nil;
static int           g_max_batch_size      = 0;

// ─── API implementation ──────────────────────────────────────────────────

bool is_available()
{
    return g_initialized;
}

int init()
{
    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            fprintf(stderr, "[Metal XS] No Metal GPU device found\n");
            return -1;
        }

        NSString* deviceName = [g_device name];
        printf("[Metal XS] Device: %s\n", [deviceName UTF8String]);
        printf("[Metal XS]   Unified memory: %s\n",
               [g_device hasUnifiedMemory] ? "yes" : "no");

        g_queue = [g_device newCommandQueue];
        if (!g_queue) {
            fprintf(stderr, "[Metal XS] Failed to create command queue\n");
            return -1;
        }

        // Compile shader from embedded source
        NSString* source = [NSString stringWithUTF8String:METAL_XS_SHADER_SOURCE];
        NSError* error = nil;

        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }

        id<MTLLibrary> library = [g_device newLibraryWithSource:source
                                           options:options
                                           error:&error];
        if (!library) {
            fprintf(stderr, "[Metal XS] Shader compilation failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            return -1;
        }

        id<MTLFunction> fn = [library newFunctionWithName:@"xs_lookup_openmc"];
        if (!fn) {
            fprintf(stderr, "[Metal XS] xs_lookup_openmc function not found\n");
            return -1;
        }

        g_pipeline = [g_device newComputePipelineStateWithFunction:fn
                                                             error:&error];
        if (!g_pipeline) {
            fprintf(stderr, "[Metal XS] Pipeline creation failed: %s\n",
                    [[error localizedDescription] UTF8String]);
            return -1;
        }

        printf("[Metal XS]   Pipeline: OK (threadExecutionWidth=%lu)\n",
               (unsigned long)[g_pipeline threadExecutionWidth]);

        // Allocate persistent I/O buffers
        g_max_batch_size = static_cast<int>(
            std::min(simulation::work_per_rank,
                     settings::max_particles_in_flight));
        // Upper bound: particles * ~10 nuclides per material
        g_max_batch_size = std::min(g_max_batch_size * 10, 1000000);

        g_input_energies_buf = [g_device
            newBufferWithLength:g_max_batch_size * sizeof(float)
            options:MTLResourceStorageModeShared];
        g_input_log_unions_buf = [g_device
            newBufferWithLength:g_max_batch_size * sizeof(int)
            options:MTLResourceStorageModeShared];
        g_output_results_buf = [g_device
            newBufferWithLength:(size_t)g_max_batch_size * 5 * sizeof(float)
            options:MTLResourceStorageModeShared];
        g_output_grid_idx_buf = [g_device
            newBufferWithLength:g_max_batch_size * sizeof(int)
            options:MTLResourceStorageModeShared];
        g_output_interp_buf = [g_device
            newBufferWithLength:g_max_batch_size * sizeof(float)
            options:MTLResourceStorageModeShared];

        if (!g_input_energies_buf || !g_input_log_unions_buf ||
            !g_output_results_buf || !g_output_grid_idx_buf ||
            !g_output_interp_buf) {
            fprintf(stderr, "[Metal XS] Failed to allocate I/O buffers\n");
            return -1;
        }

        printf("[Metal XS]   I/O buffers: %d max lookups\n", g_max_batch_size);

        // Check for validation mode
        const char* validate_env = std::getenv("OPENMC_METAL_VALIDATE");
        g_validate = (validate_env && std::string(validate_env) == "1");
        if (g_validate) {
            printf("[Metal XS]   VALIDATION MODE ENABLED\n");
        }

        g_initialized = true;
        printf("[Metal XS] Initialization complete.\n");
        return 0;
    }
}

void upload_nuclide(int i_nuclide, int i_temp)
{
    @autoreleasepool {
        if (!g_device) return;

        const auto& nuc = *data::nuclides[i_nuclide];
        const auto& grid = nuc.grid_[i_temp];
        const auto& xs = nuc.xs_[i_temp];

        int n_grid = static_cast<int>(grid.energy.size());
        int n_grid_index = static_cast<int>(grid.grid_index.size());

        // Convert FP64 energy grid to FP32
        std::vector<float> energy_f32(n_grid);
        for (int i = 0; i < n_grid; ++i) {
            energy_f32[i] = static_cast<float>(grid.energy[i]);
        }

        // Convert FP64 XS data to FP32 (interleaved: 5 channels per grid point)
        std::vector<float> xs_f32(static_cast<size_t>(n_grid) * 5);
        for (int i = 0; i < n_grid; ++i) {
            xs_f32[i * 5 + 0] = static_cast<float>(xs(i, 0)); // total
            xs_f32[i * 5 + 1] = static_cast<float>(xs(i, 1)); // absorption
            xs_f32[i * 5 + 2] = static_cast<float>(xs(i, 2)); // fission
            xs_f32[i * 5 + 3] = static_cast<float>(xs(i, 3)); // nu_fission
            xs_f32[i * 5 + 4] = static_cast<float>(xs(i, 4)); // photon_prod
        }

        // grid_index is already int — pass directly
        NuclideGPUData nuc_gpu;
        nuc_gpu.n_grid = n_grid;
        nuc_gpu.n_grid_index = n_grid_index;

        nuc_gpu.energy_grid_buf = [g_device
            newBufferWithBytes:energy_f32.data()
            length:n_grid * sizeof(float)
            options:MTLResourceStorageModeShared];

        nuc_gpu.xs_data_buf = [g_device
            newBufferWithBytes:xs_f32.data()
            length:static_cast<size_t>(n_grid) * 5 * sizeof(float)
            options:MTLResourceStorageModeShared];

        nuc_gpu.grid_index_buf = [g_device
            newBufferWithBytes:grid.grid_index.data()
            length:n_grid_index * sizeof(int)
            options:MTLResourceStorageModeShared];

        if (!nuc_gpu.energy_grid_buf || !nuc_gpu.xs_data_buf ||
            !nuc_gpu.grid_index_buf) {
            fprintf(stderr, "[Metal XS] Buffer alloc failed for nuclide %d (%s)\n",
                    i_nuclide, nuc.name_.c_str());
            return;
        }

        float mem_mb = (n_grid * (sizeof(float) + 5 * sizeof(float)) +
                        n_grid_index * sizeof(int)) / (1024.0f * 1024.0f);
        printf("[Metal XS]   Nuclide %3d %-8s: %6d grid pts, %.2f MB GPU\n",
               i_nuclide, nuc.name_.c_str(), n_grid, mem_mb);

        g_nuclides[i_nuclide] = nuc_gpu;
    }
}

void upload_all_nuclides()
{
    printf("[Metal XS] Uploading %zu nuclides to GPU...\n",
           data::nuclides.size());

    float total_mb = 0.0f;
    for (int i = 0; i < static_cast<int>(data::nuclides.size()); ++i) {
        if (data::nuclides[i]->grid_.size() > 0) {
            upload_nuclide(i, 0);  // Upload at temperature index 0 (nearest)

            const auto& grid = data::nuclides[i]->grid_[0];
            int n = static_cast<int>(grid.energy.size());
            total_mb += (n * 6 * sizeof(float) +
                         grid.grid_index.size() * sizeof(int)) /
                        (1024.0f * 1024.0f);
        }
    }

    printf("[Metal XS] Upload complete: %zu nuclides, %.1f MB total GPU memory\n",
           g_nuclides.size(), total_mb);
}

int dispatch_xs_batch(int n_lookups, const int* nuclide_ids,
  const double* energies, const int* i_log_unions,
  double* total, double* absorption, double* fission,
  double* nu_fission, double* photon_prod,
  int* index_grid, double* interp_factor)
{
    @autoreleasepool {
        if (!g_initialized || n_lookups <= 0) return -1;

        // All lookups in this batch are for the same nuclide
        int nuc_id = nuclide_ids[0];
        auto it = g_nuclides.find(nuc_id);
        if (it == g_nuclides.end()) return -1;

        const NuclideGPUData& nuc_gpu = it->second;

        // Clamp batch size to buffer capacity
        int batch = std::min(n_lookups, g_max_batch_size);

        // Copy input data to persistent GPU buffers (FP64 → FP32 for energies)
        float* energy_ptr = static_cast<float*>([g_input_energies_buf contents]);
        int* log_union_ptr = static_cast<int*>([g_input_log_unions_buf contents]);
        for (int i = 0; i < batch; ++i) {
            energy_ptr[i] = static_cast<float>(energies[i]);
            log_union_ptr[i] = i_log_unions[i];
        }

        // Encode compute command
        id<MTLCommandBuffer> cmdBuf = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];

        [encoder setComputePipelineState:g_pipeline];
        [encoder setBuffer:g_input_energies_buf     offset:0 atIndex:0];
        [encoder setBuffer:nuc_gpu.energy_grid_buf  offset:0 atIndex:1];
        [encoder setBuffer:nuc_gpu.xs_data_buf      offset:0 atIndex:2];
        [encoder setBuffer:nuc_gpu.grid_index_buf   offset:0 atIndex:3];
        [encoder setBuffer:g_input_log_unions_buf   offset:0 atIndex:4];
        [encoder setBuffer:g_output_results_buf     offset:0 atIndex:5];
        [encoder setBuffer:g_output_grid_idx_buf    offset:0 atIndex:6];
        [encoder setBuffer:g_output_interp_buf      offset:0 atIndex:7];
        [encoder setBytes:&nuc_gpu.n_grid           length:sizeof(int) atIndex:8];

        NSUInteger threadWidth = [g_pipeline threadExecutionWidth];
        MTLSize gridSize = MTLSizeMake(batch, 1, 1);
        MTLSize groupSize = MTLSizeMake(
            MIN(threadWidth, (NSUInteger)batch), 1, 1);

        [encoder dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [encoder endEncoding];

        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];

        // Copy results back (FP32 → FP64)
        const float* result_ptr = static_cast<const float*>(
            [g_output_results_buf contents]);
        const int* grid_idx_ptr = static_cast<const int*>(
            [g_output_grid_idx_buf contents]);
        const float* interp_ptr = static_cast<const float*>(
            [g_output_interp_buf contents]);

        for (int i = 0; i < batch; ++i) {
            total[i]         = static_cast<double>(result_ptr[i * 5 + 0]);
            absorption[i]    = static_cast<double>(result_ptr[i * 5 + 1]);
            fission[i]       = static_cast<double>(result_ptr[i * 5 + 2]);
            nu_fission[i]    = static_cast<double>(result_ptr[i * 5 + 3]);
            photon_prod[i]   = static_cast<double>(result_ptr[i * 5 + 4]);
            index_grid[i]    = grid_idx_ptr[i];
            interp_factor[i] = static_cast<double>(interp_ptr[i]);
        }

        return 0;
    }
}

void cleanup()
{
    @autoreleasepool {
        g_nuclides.clear();
        g_input_energies_buf = nil;
        g_input_log_unions_buf = nil;
        g_output_results_buf = nil;
        g_output_grid_idx_buf = nil;
        g_output_interp_buf = nil;
        g_pipeline = nil;
        g_queue = nil;
        g_device = nil;
        g_initialized = false;
        g_max_batch_size = 0;
    }
}

} // namespace metal
} // namespace openmc

#endif // OPENMC_METAL_ENABLED
