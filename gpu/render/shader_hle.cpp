// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The game's buffer copy compute shader done as buffer copies: its control buffer lists
// (destination, source, count) records of one stride; copies close together are grouped so
// that each group needs one source and one destination buffer, and each group is one dispatch
// of buffer_multi_copy.comp (or vkCmdCopyBuffer for a few copies).
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/alignment.h"
#include "common/types.h"
#include "shim/bb_env.h"

#if __has_include(<xxhash.h>)
#if defined(BINE_TASK1_STANDALONE_TEST) && !defined(XXH_INLINE_ALL)
#define XXH_INLINE_ALL
#endif
#include <xxhash.h>
#define BINE_HAVE_SYSTEM_XXHASH 1
#else
#define BINE_HAVE_SYSTEM_XXHASH 0
#endif

#ifndef BINE_TASK1_STANDALONE_TEST
#include "bbgpu/shaders/buffer_multi_copy_comp.h"
#include "bbport_toggles.h"
#include "shim/bine_host_bridge.h"
#include "render/runtime.h"
#include "render/scheduler.h"
#include "vulkan/shader_module.h"
#include "vulkan/instance.h"
#include "render/rasterizer.h"
#include "shader/info.h"
#include "render/vk_gpu_profiler.h"
#include "render/shader_hle.h"

extern std::unique_ptr<BbCp::CommandProcessor> liverpool;
#endif

#ifndef BINE_TASK1_STANDALONE_TEST
namespace Vulkan {

// The copy shader runs ~57 times per frame with ~1024 small ranges each. As one
// vkCmdCopyBuffer with that many regions it cost ~37 ns of GPU time per range (~2.1 ms per
// frame) plus the recording; buffer_multi_copy.comp copies all ranges in one dispatch.
static bool MultiCopy(Rasterizer& rasterizer, const VideoCore::Buffer* src,
                      const VideoCore::Buffer* dst, std::span<const vk::BufferCopy> copies) {
    if (BbToggle::Disabled(BbToggle::MultiCopyShader) || copies.size() < 8) {
        return false;
    }
    u64 src_min = ~0ull;
    u64 src_max = 0;
    u64 dst_min = ~0ull;
    u64 dst_max = 0;
    for (const auto& entry : copies) {
        if (((entry.srcOffset | entry.dstOffset | entry.size) & 3u) != 0) {
            return false;
        }
        const u64 s_end = entry.srcOffset + entry.size;
        const u64 d_end = entry.dstOffset + entry.size;
        src_min = std::min(src_min, entry.srcOffset);
        dst_min = std::min(dst_min, entry.dstOffset);
        src_max = std::max(src_max, s_end);
        dst_max = std::max(dst_max, d_end);
    }
    auto& runtime = rasterizer.GetRuntime();
    auto& scheduler = runtime.GetScheduler();
    if (scheduler.InSecondary()) {
        // The multi-copy dispatch cannot go into a RENDER_PASS_CONTINUE secondary; the pass is
        // replayed inline, where this runs again outside the capture.
        scheduler.RefuseSecondary(VkGameSecondaries::AbortReason::Ordered);
        return false;
    }
    const auto& instance = runtime.GetInstance();
    const u64 align = instance.StorageMinAlignment();
    src_min = Common::AlignDown(src_min, align);
    dst_min = Common::AlignDown(dst_min, align);

    struct Pipeline {
        vk::UniqueDescriptorSetLayout set_layout;
        vk::UniquePipelineLayout layout;
        vk::UniquePipeline pipeline;
    };
    static Pipeline pipe = [&] {
        const auto device = instance.GetDevice();
        Pipeline created;
        std::array<vk::DescriptorSetLayoutBinding, 3> dsl_bindings{};
        for (u32 idx = 0; idx < 3; ++idx) {
            dsl_bindings[idx].binding = idx;
            dsl_bindings[idx].descriptorType = vk::DescriptorType::eStorageBuffer;
            dsl_bindings[idx].descriptorCount = 1;
            dsl_bindings[idx].stageFlags = vk::ShaderStageFlagBits::eCompute;
        }
        vk::DescriptorSetLayoutCreateInfo dsl_info{};
        dsl_info.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
        dsl_info.bindingCount = u32(dsl_bindings.size());
        dsl_info.pBindings = dsl_bindings.data();
        created.set_layout = Check(device.createDescriptorSetLayoutUnique(dsl_info));

        vk::PushConstantRange pc_range{};
        pc_range.stageFlags = vk::ShaderStageFlagBits::eCompute;
        pc_range.offset = 0;
        pc_range.size = sizeof(u32);
        const vk::DescriptorSetLayout raw_dsl = *created.set_layout;
        vk::PipelineLayoutCreateInfo pl_info{};
        pl_info.setLayoutCount = 1;
        pl_info.pSetLayouts = &raw_dsl;
        pl_info.pushConstantRangeCount = 1;
        pl_info.pPushConstantRanges = &pc_range;
        created.layout = Check(device.createPipelineLayoutUnique(pl_info));

        const auto cs_mod = CompileSPV(BUFFER_MULTI_COPY_COMP, device);
        vk::ComputePipelineCreateInfo cp_info{};
        cp_info.stage.stage = vk::ShaderStageFlagBits::eCompute;
        cp_info.stage.module = cs_mod;
        cp_info.stage.pName = "main";
        cp_info.layout = *created.layout;
        created.pipeline = Check(device.createComputePipelineUnique({}, cp_info));
        device.destroyShaderModule(cs_mod);
        return created;
    }();

    // The region table goes into the stream buffer (host writes, visible at submission).
    thread_local std::vector<u32> regions;
    regions.resize(copies.size() * 4);
    for (size_t i = 0; i < copies.size(); ++i) {
        regions[i * 4 + 0] = static_cast<u32>((copies[i].srcOffset - src_min) / 4);
        regions[i * 4 + 1] = static_cast<u32>((copies[i].dstOffset - dst_min) / 4);
        regions[i * 4 + 2] = static_cast<u32>(copies[i].size / 4);
        regions[i * 4 + 3] = 0;
    }
    auto& stream = rasterizer.GetBufferCache().GetStreamBuffer();
    const u64 table_size = regions.size() * sizeof(u32);
    const u64 table_offset = stream.Copy(regions.data(), table_size, align);

    if (auto* profiler = GpuProfiler::Get()) {
        profiler->Mark(0xC0B1ull, [] { return std::string{"copy shader HLE: barrier + dispatch"}; });
    }
    scheduler.EndRendering();
    const u64 src_size = src_max - src_min, dst_size = dst_max - dst_min;
    if (runtime.IsBufferAccessed(src, src_min, src_size) ||
        runtime.IsBufferAccessed(dst, dst_min, dst_size, true)) {
        runtime.FlushBarriers();
    }
    const u32 count = static_cast<u32>(copies.size());
    scheduler.RecordCrumb({.name = "HLE copy shader"}, [src_h = src->Handle(), dst_h = dst->Handle(),
                                                       tbl_h = stream.Handle(), src_min, src_size,
                                                       dst_min, dst_size, table_offset, table_size,
                                                       count](vk::CommandBuffer cmdbuf) {
        const std::array<vk::DescriptorBufferInfo, 3> buf_infos{{
            {src_h, src_min, src_size},
            {dst_h, dst_min, dst_size},
            {tbl_h, table_offset, table_size},
        }};
        std::array<vk::WriteDescriptorSet, 3> desc_writes{};
        for (u32 idx = 0; idx < 3; ++idx) {
            desc_writes[idx].dstBinding = idx;
            desc_writes[idx].descriptorCount = 1;
            desc_writes[idx].descriptorType = vk::DescriptorType::eStorageBuffer;
            desc_writes[idx].pBufferInfo = &buf_infos[idx];
        }
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *pipe.pipeline);
        cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipe.layout, 0, desc_writes);
        cmdbuf.pushConstants(*pipe.layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(count),
                             &count);
        cmdbuf.dispatch(count, 1, 1);
    });
    runtime.AccessBuffer(src, src_min, src_size, vk::PipelineStageFlagBits2::eComputeShader,
                         vk::AccessFlagBits2::eShaderRead);
    runtime.AccessBuffer(dst, dst_min, dst_size, vk::PipelineStageFlagBits2::eComputeShader,
                         vk::AccessFlagBits2::eShaderWrite);
    return true;
}

/// The copy shader's three formatted buffers: control records, source and destination.
static bool ExecuteCopyShaderHLE(const Shader::Info& info, const Gcn::ComputeProgram& cs_program,
                                 Rasterizer& rasterizer) {
    auto& runtime = rasterizer.GetRuntime();
    auto& buffer_cache = rasterizer.GetBufferCache();
    if (runtime.GetScheduler().InSecondary()) {
        // The HLE copy ends the render pass and records buffer copies or a dispatch; a
        // RENDER_PASS_CONTINUE secondary can hold neither. The inline replay copies for real.
        runtime.GetScheduler().RefuseSecondary(VkGameSecondaries::AbortReason::Ordered);
        return true;
    }

    std::array<Gcn::Buffer, 3> buf_sharps{};
    for (u32 b_idx = 0; b_idx < buf_sharps.size(); ++b_idx) {
        buf_sharps[b_idx] = info.buffers[b_idx].GetSharp(info);
    }
    const Gcn::Buffer& ctl_sharp = buf_sharps[0];
    const Gcn::Buffer& src_sharp = buf_sharps[1];
    const Gcn::Buffer& dst_sharp = buf_sharps[2];
    const u32 elem_stride = src_sharp.GetStride();
    ASSERT(elem_stride == dst_sharp.GetStride());

    struct CtrlRec {
        u32 dst;
        u32 src;
        u32 last;
    };
    static_assert(sizeof(CtrlRec) == 12);
    const u32 ctl_stride = ctl_sharp.GetStride();
    ASSERT(ctl_stride == sizeof(CtrlRec));
    const auto* records = reinterpret_cast<const CtrlRec*>(ctl_sharp.base_address);

    static std::vector<vk::BufferCopy> copies;
    copies.resize(0);
    if (copies.capacity() < cs_program.dim_x) {
        copies.reserve(cs_program.dim_x);
    }
    static const bool trace_on = bb_env("BB_COPY_SHADER_TRACE") != nullptr;
    if (trace_on) {
        static auto prev_log = std::chrono::steady_clock::now();
        static u32 calls = 0;
        ++calls;
        const auto cur_time = std::chrono::steady_clock::now();
        if (cur_time - prev_log > std::chrono::seconds(2)) {
            prev_log = cur_time;
            u64 total_bytes = 0;
            u64 lo = ~0ull;
            u64 hi = 0;
            for (u32 idx = 0; idx < cs_program.dim_x; ++idx) {
                const u64 cnt = static_cast<u64>(records[idx].last) + 1ULL;
                total_bytes += cnt * elem_stride;
                const u64 lo_addr = static_cast<u64>(records[idx].dst) * elem_stride;
                const u64 hi_addr = lo_addr + cnt * elem_stride;
                lo = std::min(lo, lo_addr);
                hi = std::max(hi, hi_addr);
            }
            std::printf("Copy shader: %u calls; this one %u ranges %llu bytes; ctl %#llx size %u; "
                        "src %#llx size %u stride %u fmt %u/%u; dst %#llx size %u stride %u fmt "
                        "%u/%u; dst touched %#llx..%#llx; threads %u x %u, user data %u regs\n",
                        calls, cs_program.dim_x, (unsigned long long)total_bytes,
                        (unsigned long long)ctl_sharp.base_address, u32(ctl_sharp.GetSize()),
                        (unsigned long long)src_sharp.base_address, u32(src_sharp.GetSize()),
                        u32(elem_stride), u32(src_sharp.GetDataFmt()),
                        u32(src_sharp.GetNumberFmt()),
                        (unsigned long long)dst_sharp.base_address, u32(dst_sharp.GetSize()),
                        u32(dst_sharp.GetStride()), u32(dst_sharp.GetDataFmt()),
                        u32(dst_sharp.GetNumberFmt()), (unsigned long long)lo,
                        (unsigned long long)hi, cs_program.num_thread_x.full,
                        cs_program.num_thread_y.full, u32(info.UserData().size()));
            calls = 0;
        }
    }

    for (u32 idx = 0; idx < cs_program.dim_x; ++idx) {
        const auto& rec = records[idx];
        const vk::DeviceSize byte_count = static_cast<vk::DeviceSize>(rec.last + 1) * elem_stride;
        copies.emplace_back(static_cast<vk::DeviceSize>(rec.src) * elem_stride,
                            static_cast<vk::DeviceSize>(rec.dst) * elem_stride, byte_count);
    }

    // Grouping distance: 64 KiB. The copies are a few KiB spread over up to 57 MiB, and
    // each batch synchronizes (uploads, marks GPU-modified) its whole range: GPU time of the copy
    // shader 1.5 -> 0.6 ms/frame, GPU busy 85% -> 77%, frame rate no lower.
    // BB_COPY_MERGE_KB overrides it.
    static const vk::DeviceSize merge_limit = [] {
        const char* env = bb_env("BB_COPY_MERGE_KB");
        return env ? vk::DeviceSize(std::strtoull(env, nullptr, 10)) * 1024 : vk::DeviceSize(64_KB);
    }();
    // Groups: copies are added while the group's source and destination spans stay within the
    // merge distance.
    u32 group_lo = 0;
    while (group_lo < copies.size()) {
        auto src_lo = copies[group_lo].srcOffset;
        auto src_hi = src_lo + copies[group_lo].size;
        auto dst_lo = copies[group_lo].dstOffset;
        auto dst_hi = dst_lo + copies[group_lo].size;
        u32 group_hi = group_lo + 1;
        while (group_hi < copies.size()) {
            const auto& next = copies[group_hi];
            const auto next_src_lo = std::min(src_lo, next.srcOffset);
            const auto next_src_hi = std::max(src_hi, next.srcOffset + next.size);
            const auto next_dst_lo = std::min(dst_lo, next.dstOffset);
            const auto next_dst_hi = std::max(dst_hi, next.dstOffset + next.size);
            if (next_src_hi - next_src_lo > merge_limit ||
                next_dst_hi - next_dst_lo > merge_limit) {
                break;
            }
            src_lo = next_src_lo;
            src_hi = next_src_hi;
            dst_lo = next_dst_lo;
            dst_hi = next_dst_hi;
            ++group_hi;
        }
        auto [src_buf, src_buf_offset] =
            buffer_cache.ObtainBuffer(src_sharp.base_address + src_lo, src_hi - src_lo, false);
        // BB_EXP_COPY_SRC_SNAPSHOT=1 (experiment): the source bytes as they are now, in the stream
        // buffer (what the old memory model did), not read in place when the GPU gets there.
        static const bool snapshot = bb_env("BB_EXP_COPY_SRC_SNAPSHOT") != nullptr;
        if (snapshot && src_hi - src_lo <= 256_KB &&
            !buffer_cache.IsRegionGpuModified(src_sharp.base_address + src_lo,
                                              src_hi - src_lo)) {
            auto& stream = buffer_cache.GetStreamBuffer();
            src_buf_offset = stream.Copy(
                reinterpret_cast<const void*>(src_sharp.base_address + src_lo), src_hi - src_lo,
                runtime.GetInstance().StorageMinAlignment());
            src_buf = &stream;
        }
        const auto [dst_buf, dst_buf_offset] =
            buffer_cache.ObtainBuffer(dst_sharp.base_address + dst_lo, dst_hi - dst_lo, true);
        const auto group = std::span{copies}.subspan(group_lo, group_hi - group_lo);
        for (auto& entry : group) {
            entry.srcOffset = entry.srcOffset - src_lo + src_buf_offset;
            entry.dstOffset = entry.dstOffset - dst_lo + dst_buf_offset;
        }
        LOG_TRACE(Render_Vulkan, "HLE buffer copy: src_size = {}, dst_size = {}", src_hi - src_lo,
                  dst_hi - dst_lo);
        if (!MultiCopy(rasterizer, src_buf, dst_buf, group)) {
            runtime.CopyBuffer(src_buf, dst_buf, group);
        }
        group_lo = group_hi;
    }

    return true;
}

bool ExecuteShaderHLE(const Shader::Info& info, const Gcn::Regs& regs,
                      const Gcn::ComputeProgram& cs_program, Rasterizer& rasterizer) {
    // The game's buffer copy shader, from its profile (games/); nothing else is replaced.
    const u64 copy_shader = BineHost::BufferCopyShader();
    if (copy_shader != 0 && info.pgm_hash == copy_shader) {
        // With the game's memory in place the game's shader runs (translated), reading its
        // copy list when the GPU executes it. BB_COPY_SHADER_NATIVE=0: the list read on the CPU
        // when the dispatch is recorded, copies of our own (before). Experiment bit 2 inverts it
        // while the game runs. The layer's paged stores now write through to guest memory while
        // keeping the current mirrors in sync, so the original shader is the default here too.
        static const bool native_env = [copy_shader] {
            const char* env = bb_env("BB_COPY_SHADER_NATIVE");
            const bool native = !env || env[0] != '0';
            const bool translated = native != BbToggle::Experiment(2);
            std::printf("GPU: buffer copy shader %llx: %s%s (BB_COPY_SHADER_NATIVE=0: HLE)\n",
                        (unsigned long long)copy_shader,
                        translated ? "original translated shader" : "HLE",
                        translated && VideoCore::BufferCache::LayerPagedActive()
                            ? ", paged writes through to guest memory" : "");
            return native;
        }();
        if (native_env != BbToggle::Experiment(2)) {
            return false;
        }
        // Its destinations stay in the game's memory, as when it runs as itself (see
        // Rasterizer::DispatchRecord): our translator reads what it copies there on the CPU.
        auto& buffer_cache = rasterizer.GetBufferCache();
        buffer_cache.force_writes_in_place = true;
        const bool done = ExecuteCopyShaderHLE(info, cs_program, rasterizer);
        buffer_cache.force_writes_in_place = false;
        return done;
    }
    return false;
}

} // namespace Vulkan
#endif // BINE_TASK1_STANDALONE_TEST

namespace Vulkan {

namespace {

using CopyRange = std::pair<unsigned long long, unsigned long long>;

/// The copy shader's control buffer: one entry per workgroup.
struct CopyControl {
    u32 dst_idx;
    u32 src_idx;
    u32 end;
};

struct CopyMemoKey {
    u64 hash = 0;
    u64 base = 0;
    u64 stride = 0;
    u64 gap = 0;
    u32 groups = 0;
    u32 destinations = 0;
    bool operator==(const CopyMemoKey&) const = default;
};

struct CopyMemoKeyHash {
    size_t operator()(const CopyMemoKey& key) const noexcept {
        u64 h = key.hash ^ (key.base * 0x9E3779B97F4A7C15ull) ^
                (key.stride * 0xBF58476D1CE4E5B9ull) ^ (key.gap * 0x94D049BB133111EBull) ^
                u64(key.groups) ^ (u64(key.destinations) << 63);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

[[nodiscard]] inline u64 HashCopyControlBytes(const void* data, size_t len) noexcept {
#if BINE_HAVE_SYSTEM_XXHASH
    return XXH3_64bits(data, len);
#else
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    u64 h = 0x9E3779B97F4A7C15ull ^ (u64(len) * 0xBF58476D1CE4E5B9ull);
    size_t i = 0;
    while (i + 8u <= len) {
        u64 w = 0;
        std::memcpy(&w, bytes + i, sizeof(w));
        h ^= w;
        h = std::rotl(h, 27) * 0x94D049BB133111EBull + 0x9E3779B97F4A7C15ull;
        i += 8u;
    }
    while (i < len) {
        h ^= u64(bytes[i]);
        h *= 0x100000001B3ull;
        ++i;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h;
#endif
}

[[nodiscard]] bool CopyHleRadixMemoEnabled() noexcept {
    static std::atomic<u64> cached_state{0};
    const u32 ep = bb_env_cache_epoch();
    const u64 cur = cached_state.load(std::memory_order_relaxed);
    if (static_cast<u32>(cur >> 32) == ep && (cur & 2ull) != 0ull) {
        return (cur & 1ull) != 0ull;
    }
    const bool on = !bb_env_off("BB_COPY_HLE_RADIX_MEMO");
    cached_state.store((u64(ep) << 32) | 2ull | (on ? 1ull : 0ull), std::memory_order_relaxed);
    return on;
}

/// Heap-allocated per-thread scratch & 4-way set-associative ring-arena cache (TLS footprint: 8 B).
struct CopyHleThreadState {
    static constexpr size_t kNumSets = 1024u;
    static constexpr size_t kWays = 4u; // 4096 total slots
    static constexpr size_t kArenaCap = 65536u;

    struct Slot {
        CopyMemoKey key{};
        u64 arena_pos = 0; // monotonic write cursor in `arena`; `arena_epoch = arena_pos >> 16`
        u64 last_used = 0;
        u32 len = 0;
        bool valid = false;
    };

    std::vector<size_t> runs{};
    std::vector<size_t> next_runs{};
    std::vector<CopyRange> scratch{};
    std::array<std::array<u32, 256>, 8> radix_hist{};

    std::array<std::array<Slot, kWays>, kNumSets> sets{};
    std::array<CopyRange, kArenaCap> arena{};
    u64 arena_write_pos = 0;
    u64 access_clock = 0;

    // Legacy fallback map (`BB_COPY_HLE_RADIX_MEMO=0`):
    std::unordered_map<CopyMemoKey, std::vector<CopyRange>, CopyMemoKeyHash> legacy_memo{};

    void ResetMemo() noexcept {
        for (auto& set : sets) {
            for (auto& slot : set) {
                slot = Slot{};
            }
        }
        arena_write_pos = 0;
        access_clock = 0;
        legacy_memo.clear();
    }
};

CopyHleThreadState& GetCopyHleThreadState() {
    static thread_local std::unique_ptr<CopyHleThreadState> tls_state;
    if (!tls_state) {
        tls_state = std::make_unique<CopyHleThreadState>();
    }
    return *tls_state;
}

/// Adaptive 8-bit LSD Radix Sort on `(range.first - min_first)` producing exact `std::sort` order.
void RadixSortCopyRanges(CopyRange* data, size_t n, CopyHleThreadState& st) {
    if (n <= 1u) {
        return;
    }
    u64 min_k = data[0].first;
    u64 max_k = data[0].first;
    for (size_t i = 1u; i < n; ++i) {
        const u64 k = data[i].first;
        if (k < min_k) min_k = k;
        if (k > max_k) max_k = k;
    }
    const u64 span = max_k - min_k;
    if (span == 0ull) {
        std::sort(data, data + n,
                  [](const CopyRange& a, const CopyRange& b) { return a.second < b.second; });
        return;
    }

    const unsigned active_bits = 64u - static_cast<unsigned>(std::countl_zero(span));
    const unsigned num_passes = (active_bits + 7u) / 8u; // 1..8 passes

    for (unsigned p = 0u; p < num_passes; ++p) {
        st.radix_hist[p].fill(0u);
    }
    for (size_t i = 0u; i < n; ++i) {
        const u64 rel = data[i].first - min_k;
        for (unsigned p = 0u; p < num_passes; ++p) {
            ++st.radix_hist[p][static_cast<size_t>((rel >> (p * 8u)) & 0xFFull)];
        }
    }

    st.scratch.resize(n);
    CopyRange* src = data;
    CopyRange* dst = st.scratch.data();

    for (unsigned p = 0u; p < num_passes; ++p) {
        const unsigned shift = p * 8u;
        const u32 first_bucket = static_cast<u32>(((data[0].first - min_k) >> shift) & 0xFFull);
        if (st.radix_hist[p][first_bucket] == n) {
            continue; // All keys share the same byte in this pass.
        }
        std::array<u32, 256> offs{};
        u32 sum = 0u;
        for (size_t b = 0u; b < 256u; ++b) {
            offs[b] = sum;
            sum += st.radix_hist[p][b];
        }
        for (size_t i = 0u; i < n; ++i) {
            const size_t b = static_cast<size_t>(((src[i].first - min_k) >> shift) & 0xFFull);
            dst[offs[b]++] = src[i];
        }
        std::swap(src, dst);
    }

    if (src != data) {
        std::copy(src, src + n, data);
    }

    // Break equal-`first` ties by `second` for 100% bit-exact match with `std::sort`.
    for (size_t i = 0u; i + 1u < n;) {
        if (data[i].first != data[i + 1u].first) {
            ++i;
            continue;
        }
        size_t j = i + 2u;
        while (j < n && data[j].first == data[i].first) {
            ++j;
        }
        if (j - i == 2u) {
            if (data[i + 1u].second < data[i].second) {
                std::swap(data[i], data[i + 1u]);
            }
        } else {
            std::sort(data + i, data + j,
                      [](const CopyRange& a, const CopyRange& b) { return a.second < b.second; });
        }
        i = j;
    }
}

/// Merges out[first..] ([begin, end) pairs) where one begins within `gap` of the end of what
/// precedes it in address order.
void MergeRanges(std::vector<CopyRange>& out, size_t first, u64 gap) {
    if (out.size() <= first || out.size() - first <= 1u) {
        return;
    }
    CopyHleThreadState& st = GetCopyHleThreadState();
    auto& runs = st.runs;
    runs.clear();
    runs.push_back(first);
    for (size_t i = first + 1u; i < out.size(); ++i) {
        if (out[i].first < out[i - 1u].first) {
            runs.push_back(i);
        }
    }
    runs.push_back(out.size());
    if (runs.size() > 34u) {
        if (CopyHleRadixMemoEnabled()) {
            RadixSortCopyRanges(out.data() + first, out.size() - first, st);
        } else {
            std::sort(out.begin() + ptrdiff_t(first), out.end());
        }
    } else if (runs.size() > 2u) {
        auto& scratch = st.scratch;
        auto& next = st.next_runs;
        while (runs.size() > 2u) {
            scratch.resize(out.size() - first);
            next.clear();
            for (size_t r = 0u; r + 1u < runs.size(); r += 2u) {
                const size_t lo = runs[r], mid = runs[r + 1u];
                const size_t hi = r + 2u < runs.size() ? runs[r + 2u] : mid;
                std::merge(out.begin() + ptrdiff_t(lo), out.begin() + ptrdiff_t(mid),
                           out.begin() + ptrdiff_t(mid), out.begin() + ptrdiff_t(hi),
                           scratch.begin() + ptrdiff_t(lo - first));
                next.push_back(lo);
            }
            next.push_back(out.size());
            std::copy(scratch.begin(), scratch.end(), out.begin() + ptrdiff_t(first));
            runs.swap(next);
        }
    }
    size_t merged = first;
    for (size_t i = first + 1u; i < out.size(); ++i) {
        const unsigned long long prev_end = out[merged].second;
        const bool within_gap =
            (out[i].first <= prev_end) || ((out[i].first - prev_end) <= gap);
        if (within_gap) {
            out[merged].second = std::max(prev_end, out[i].second);
        } else {
            out[++merged] = out[i];
        }
    }
    out.resize(merged + 1u);
}

void BuildRanges(std::vector<CopyRange>& out, const CopyControl* ctl, u32 groups,
                 bool destinations, u64 base, u64 stride, u64 gap) {
    if (groups == 0u) {
        return;
    }
    CopyHleThreadState& st = GetCopyHleThreadState();
    const CopyMemoKey key{
        HashCopyControlBytes(ctl, size_t(groups) * sizeof(CopyControl)),
        base,
        stride,
        gap,
        groups,
        destinations ? 1u : 0u,
    };

    if (!CopyHleRadixMemoEnabled()) {
        if (const auto it = st.legacy_memo.find(key); it != st.legacy_memo.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
            return;
        }
        const size_t first = out.size();
        for (u32 i = 0u; i < groups; ++i) {
            const u64 begin = base + u64(destinations ? ctl[i].dst_idx : ctl[i].src_idx) * stride;
            out.emplace_back(begin, begin + (u64(ctl[i].end) + 1ull) * stride);
        }
        MergeRanges(out, first, gap);
        if (st.legacy_memo.size() >= 4096u) {
            st.legacy_memo.clear();
        }
        st.legacy_memo.emplace(
            key, std::vector<CopyRange>(out.begin() + ptrdiff_t(first), out.end()));
        return;
    }

    const size_t set_idx = CopyMemoKeyHash{}(key) & (CopyHleThreadState::kNumSets - 1u);
    auto& set = st.sets[set_idx];
    for (auto& slot : set) {
        if (!slot.valid) {
            continue;
        }
        if (slot.len != 0u &&
            (st.arena_write_pos - slot.arena_pos) > CopyHleThreadState::kArenaCap) {
            slot.valid = false;
            continue;
        }
        if (slot.key == key) {
            slot.last_used = ++st.access_clock;
            if (slot.len != 0u) {
                const size_t phys =
                    static_cast<size_t>(slot.arena_pos) & (CopyHleThreadState::kArenaCap - 1u);
                out.insert(out.end(), st.arena.data() + phys, st.arena.data() + phys + slot.len);
            }
            return;
        }
    }

    const size_t first = out.size();
    for (u32 i = 0u; i < groups; ++i) {
        const u64 begin = base + u64(destinations ? ctl[i].dst_idx : ctl[i].src_idx) * stride;
        out.emplace_back(begin, begin + (u64(ctl[i].end) + 1ull) * stride);
    }
    MergeRanges(out, first, gap);

    const size_t len = out.size() - first;
    if (len > CopyHleThreadState::kArenaCap) {
        return;
    }

    size_t victim = 0u;
    bool found_free = false;
    for (size_t w = 0u; w < CopyHleThreadState::kWays; ++w) {
        auto& slot = set[w];
        if (!slot.valid ||
            (slot.len != 0u &&
             (st.arena_write_pos - slot.arena_pos) > CopyHleThreadState::kArenaCap)) {
            slot.valid = false;
            victim = w;
            found_free = true;
            break;
        }
    }
    if (!found_free) {
        u64 oldest_clk = set[0].last_used;
        for (size_t w = 1u; w < CopyHleThreadState::kWays; ++w) {
            if (set[w].last_used < oldest_clk) {
                oldest_clk = set[w].last_used;
                victim = w;
            }
        }
    }

    u64 start_pos = st.arena_write_pos;
    if (len != 0u) {
        const size_t phys = static_cast<size_t>(start_pos) & (CopyHleThreadState::kArenaCap - 1u);
        if (phys + len > CopyHleThreadState::kArenaCap) {
            start_pos += (CopyHleThreadState::kArenaCap - phys);
        }
        const size_t dst_phys =
            static_cast<size_t>(start_pos) & (CopyHleThreadState::kArenaCap - 1u);
        std::copy(out.begin() + ptrdiff_t(first), out.end(), st.arena.begin() + ptrdiff_t(dst_phys));
        st.arena_write_pos = start_pos + len;
    }

    auto& dst_slot = set[victim];
    dst_slot.key = key;
    dst_slot.arena_pos = start_pos;
    dst_slot.last_used = ++st.access_clock;
    dst_slot.len = static_cast<u32>(len);
    dst_slot.valid = true;
}

} // namespace

namespace CopyHleTest {

void MergeRangesForTest(std::vector<std::pair<unsigned long long, unsigned long long>>& out,
                        size_t first, u64 gap) {
    MergeRanges(out, first, gap);
}

void BuildRangesForTest(std::vector<std::pair<unsigned long long, unsigned long long>>& out,
                        const void* raw_ctl, u32 groups, bool destinations, u64 base, u64 stride,
                        u64 gap) {
    BuildRanges(out, static_cast<const CopyControl*>(raw_ctl), groups, destinations, base, stride,
                gap);
}

void ResetMemoForTest() noexcept {
    GetCopyHleThreadState().ResetMemo();
}

bool IsRadixMemoEnabledForTest() noexcept {
    return CopyHleRadixMemoEnabled();
}

} // namespace CopyHleTest

#ifndef BINE_TASK1_STANDALONE_TEST
static bool ValidateCopyShaderCtrl(const Shader::Info& info, u32 groups,
                                   Gcn::Buffer& ctl_sharp) {
    const u64 hle_hash = BineHost::BufferCopyShader();
    if (!hle_hash || info.pgm_hash != hle_hash || info.buffers.size() < 3 || groups == 0) {
        return false;
    }
    ctl_sharp = info.buffers[0].GetSharp(info);
    return ctl_sharp.GetStride() == sizeof(CopyControl) && ctl_sharp.base_address != 0 &&
           u64(groups) * sizeof(CopyControl) <= ctl_sharp.GetSize();
}

bool CopyShaderRanges(const Shader::Info& info, u32 groups, int which, u64 gap, u64& base,
                      std::vector<std::pair<unsigned long long, unsigned long long>>& out) {
    if (which != 1 && which != 2) {
        return false;
    }
    Gcn::Buffer ctl_sharp{};
    if (!ValidateCopyShaderCtrl(info, groups, ctl_sharp)) {
        return false;
    }
    const auto data_sharp = info.buffers[which].GetSharp(info);
    const u64 elem_stride = data_sharp.GetStride();
    if (!elem_stride) {
        return false;
    }
    const auto* ctrl_ptr = reinterpret_cast<const CopyControl*>(ctl_sharp.base_address);
    base = data_sharp.base_address;
    const size_t start_idx = out.size();
    BuildRanges(out, ctrl_ptr, groups, which == 2, base, elem_stride, gap);
    for (size_t idx = start_idx; idx < out.size(); ++idx) {
        out[idx].second -= out[idx].first;
    }
    return true;
}

bool CopyShaderEntries(const Shader::Info& info, u32 groups, std::vector<CopyEntry>& out) {
    Gcn::Buffer ctl_sharp{};
    if (!ValidateCopyShaderCtrl(info, groups, ctl_sharp)) {
        return false;
    }
    const auto src_buf = info.buffers[1].GetSharp(info);
    const auto dst_buf = info.buffers[2].GetSharp(info);
    const u64 src_step = src_buf.GetStride();
    const u64 dst_step = dst_buf.GetStride();
    if (!src_step || src_step != dst_step) {
        return false;
    }
    const auto* ctrl_ptr = reinterpret_cast<const CopyControl*>(ctl_sharp.base_address);
    for (u32 idx = 0; idx < groups; ++idx) {
        const u64 count = u64(ctrl_ptr[idx].end) + 1ULL;
        const u64 ctl_addr = ctl_sharp.base_address + u64(idx) * sizeof(CopyControl);
        out.push_back(CopyEntry{
            src_buf.base_address + u64(ctrl_ptr[idx].src_idx) * src_step,
            dst_buf.base_address + u64(ctrl_ptr[idx].dst_idx) * dst_step,
            count * dst_step,
            ctl_addr,
        });
    }
    return true;
}

bool CopyShaderDestinations(const Shader::Info& info, u32 groups, u64 gap,
                            std::vector<std::pair<unsigned long long, unsigned long long>>& out) {
    u64 unused_base = 0;
    return CopyShaderRanges(info, groups, 2, gap, unused_base, out);
}
#endif // BINE_TASK1_STANDALONE_TEST

} // namespace Vulkan

namespace Vulkan {

bool CopyDestinationsPrecise() {
    static const bool on = !bb_env_off("BB_COPY_DEST_PRECISE");
    return on;
}

unsigned long long CopyDestinationGap() {
    static const unsigned long long gap = [] {
        const char* env = bb_env("BB_COPY_DEST_GAP");
        return env ? std::strtoull(env, nullptr, 0) : 256ull;
    }();
    return gap;
}

} // namespace Vulkan
