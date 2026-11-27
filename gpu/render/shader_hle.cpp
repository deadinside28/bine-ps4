// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// The game's buffer copy compute shader done as buffer copies: its control buffer lists
// (destination, source, count) records of one stride; copies close together are grouped so
// that each group needs one source and one destination buffer, and each group is one dispatch
// of buffer_multi_copy.comp (or vkCmdCopyBuffer for a few copies).
#include <algorithm>
#include "common/alignment.h"
#include "shim/bb_env.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unordered_map>
#include <xxhash.h>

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

namespace Vulkan {

namespace {
/// Merges out[first..] ([begin, end) pairs) where one begins within `gap` of the end of what
/// precedes it in address order. The copy shader's entries come in a few ascending runs (~170
/// entries in ~6 runs): the runs are merged rather than the whole sorted (the sort was 4-6 % of the
/// recording thread).
void MergeRanges(std::vector<std::pair<unsigned long long, unsigned long long>>& out, size_t first,
                 u64 gap) {
    using Range = std::pair<unsigned long long, unsigned long long>;
    if (out.size() - first <= 1) {
        return;
    }
    thread_local std::vector<size_t> runs;
    runs.clear();
    runs.push_back(first);
    for (size_t i = first + 1; i < out.size(); ++i) {
        if (out[i].first < out[i - 1].first) {
            runs.push_back(i);
        }
    }
    runs.push_back(out.size());
    if (runs.size() > 34) {
        std::sort(out.begin() + ptrdiff_t(first), out.end());
    } else if (runs.size() > 2) {
        // Pairwise merges of neighbouring runs through a scratch copy until one run is left.
        thread_local std::vector<Range> scratch;
        thread_local std::vector<size_t> next;
        while (runs.size() > 2) {
            scratch.resize(out.size() - first);
            next.clear();
            for (size_t r = 0; r + 1 < runs.size(); r += 2) {
                const size_t lo = runs[r], mid = runs[r + 1];
                const size_t hi = r + 2 < runs.size() ? runs[r + 2] : mid;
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
    for (size_t i = first + 1; i < out.size(); ++i) {
        if (out[i].first <= out[merged].second + gap) {
            out[merged].second = std::max(out[merged].second, out[i].second);
        } else {
            out[++merged] = out[i];
        }
    }
    out.resize(merged + 1);
}

/// The copy shader's control buffer: one entry per workgroup.
struct CopyControl {
    u32 dst_idx;
    u32 src_idx;
    u32 end;
};

/// Appends the merged [begin, end) ranges the control entries name in one buffer (destinations or
/// sources). The game reissues the same copies frame after frame (~130 calls a frame of ~160
/// entries): the merge is kept by a hash of the entries and what turns them into addresses.
void BuildRanges(std::vector<std::pair<unsigned long long, unsigned long long>>& out,
                 const CopyControl* ctl, u32 groups, bool destinations, u64 base, u64 stride, u64 gap) {
    struct Key {
        u64 hash, base, stride, gap;
        u32 groups, destinations;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        size_t operator()(const Key& key) const noexcept {
            return key.hash ^ (key.base * 0x9E3779B97F4A7C15ull) ^ (key.stride << 7) ^ key.groups ^
                   (u64(key.destinations) << 63);
        }
    };
    thread_local std::unordered_map<Key, std::vector<std::pair<unsigned long long, unsigned long long>>,
                                    KeyHash> memo;
    const Key key{XXH3_64bits(ctl, size_t(groups) * sizeof(CopyControl)), base, stride, gap, groups,
                  destinations};
    if (const auto it = memo.find(key); it != memo.end()) {
        out.insert(out.end(), it->second.begin(), it->second.end());
        return;
    }
    const size_t first = out.size();
    for (u32 i = 0; i < groups; ++i) {
        const u64 begin = base + u64(destinations ? ctl[i].dst_idx : ctl[i].src_idx) * stride;
        out.emplace_back(begin, begin + (u64(ctl[i].end) + 1) * stride);
    }
    MergeRanges(out, first, gap);
    if (memo.size() >= 4096) {
        memo.clear();
    }
    memo.emplace(key, std::vector<std::pair<unsigned long long, unsigned long long>>(
                          out.begin() + ptrdiff_t(first), out.end()));
}
} // namespace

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
