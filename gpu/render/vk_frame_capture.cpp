// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "render/vk_frame_capture.h"
#include "shim/bb_env.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <format>
#include <mutex>
#include <unordered_map>

#include <xxhash.h>

#include "vulkan/vk_common.h"
#include "textures/image_info.h"

namespace Vulkan {

namespace {

struct CaptureTarget {
    VAddr address{};
    u32 size{};
    vk::Format format{};
    u32 width{}, height{};
    u64 content_hash{};
    bool operator==(const CaptureTarget&) const = default;
};

struct DrawRecord {
    u64 key{};
    u64 pipeline{};
    u64 vs_hash{};
    u64 ps_hash{};
    u32 num_indices{}, num_instances{}, first_vertex{}, first_instance{};
    u32 pick_id{};
    std::vector<CaptureTarget> textures;
};

struct Entry {
    bool compute{};
    bool display{};
    std::vector<CaptureTarget> colors;
    CaptureTarget depth;
    u32 draws{};
    u64 indices{};
    std::vector<u64> shaders; ///< vs/ps pairs (graphics) or cs (compute), first few
    std::vector<std::pair<CaptureTarget, bool>> sampled; ///< textures (false) and storage images (true)
    std::vector<DrawRecord> draw_list;
    std::string note;
    std::vector<std::string> buffers; ///< dumped constants, per draw
};

// GPU thread only.
std::vector<Entry> entries;
std::vector<std::pair<CaptureTarget, bool>> pending_sampled;
std::vector<std::string> pending_buffers;
// Content hashes of the images seen in this capture, by address/size/format: a texture bound by
// many draws is read and hashed once.
std::unordered_map<u64, u64> content_hashes;
// Whether the trigger-file capture also writes its text report (the overlay's does not).
std::atomic<bool> write_text{true};

bool pass_open = false;
std::mutex display_mutex;
std::vector<VAddr> display_buffers;
// bbport: read on every draw; the game registers a handful of display buffers once.
std::array<std::atomic<VAddr>, 16> display_list{};
std::atomic<u32> display_count{0};

// The overlay's filter: one key, read on the draw thread.
std::atomic<u32> filter_mode{0};
std::atomic<u64> filter_key{0};

// The frame picker (only during an armed/recording capture): the next capture records draw IDs.
std::atomic<bool> pick_wanted{false};
std::atomic<bool> pick_recording{false}; // GPU thread writes at frame boundaries
u32 pick_next_id = 0;                    // GPU thread
u64 pick_pending_epoch = 0;  // GPU thread; the frame snapshot the readback belongs to
std::mutex pick_mutex;
std::vector<u32> pick_pixels;
u32 pick_width = 0, pick_height = 0;
u64 pick_epoch = 0;
std::atomic<float> frame_aspect{16.0f / 9.0f};

// The last captured frame, published once the recording thread has it.
std::mutex snapshot_mutex;
std::shared_ptr<const FrameCapture::Frame> snapshot;
u64 snapshot_epoch = 0;

CaptureTarget ToTarget(const VideoCore::ImageInfo& info) {
    return {.address = info.guest_address,
            .size = info.guest_size,
            .format = info.pixel_format,
            .width = info.size.width,
            .height = info.size.height};
}

u64 ContentHash(const VideoCore::ImageInfo& info) {
    if (info.guest_address == 0 || info.guest_size == 0) {
        return 0;
    }
    const u64 id = XXH3_64bits(&info.guest_address, sizeof(info.guest_address)) ^
                   (u64{info.guest_size} * 0x9E3779B97F4A7C15ull) ^
                   (u64{static_cast<u32>(info.pixel_format)} << 32);
    if (const auto it = content_hashes.find(id); it != content_hashes.end()) {
        return it->second;
    }
    // One image is hashed once per capture; a huge one is bounded so a capture stays a pause.
    const u32 bytes = std::min<u32>(info.guest_size, 64u << 20);
    const u64 hash = XXH3_64bits(std::bit_cast<const u8*>(info.guest_address), bytes);
    content_hashes.emplace(id, hash);
    return hash;
}

std::string Describe(const CaptureTarget& t) {
    if (!t.address) {
        return "-";
    }
    return std::format("{:#x} {} {}x{}{}", t.address, vk::to_string(t.format), t.width, t.height,
                       t.content_hash ? std::format(" hash {:016x}", t.content_hash) : "");
}

void AddSampled(Entry& entry) {
    for (const auto& s : pending_sampled) {
        if (entry.sampled.size() < 32 &&
            std::ranges::find(entry.sampled, s) == entry.sampled.end()) {
            entry.sampled.push_back(s);
        }
    }
    pending_sampled.clear();
}

void AddShader(Entry& entry, u64 hash) {
    if (entry.shaders.size() < 8 && std::ranges::find(entry.shaders, hash) == entry.shaders.end()) {
        entry.shaders.push_back(hash);
    }
}

void AddBuffers(Entry& entry) {
    // Constants of full-screen passes (post-processing: camera matrices) and of the first draw
    // of each geometry pass.
    if (entry.draws <= 4) {
        for (auto& b : pending_buffers) {
            entry.buffers.push_back(std::move(b));
        }
    }
    pending_buffers.clear();
}

void Publish() {
    auto frame = std::make_shared<FrameCapture::Frame>();
    frame->epoch = ++snapshot_epoch;
    frame->passes.reserve(entries.size());
    for (const auto& e : entries) {
        FrameCapture::Pass pass;
        pass.compute = e.compute;
        pass.display = e.display;
        pass.colors.reserve(e.colors.size());
        for (const auto& color : e.colors) {
            pass.colors.push_back({.address = color.address,
                                   .size = color.size,
                                   .format = color.format,
                                   .width = color.width,
                                   .height = color.height,
                                   .content_hash = color.content_hash});
        }
        pass.depth = {.address = e.depth.address,
                      .size = e.depth.size,
                      .format = e.depth.format,
                      .width = e.depth.width,
                      .height = e.depth.height,
                      .content_hash = e.depth.content_hash};
        pass.dispatch_count = e.compute ? e.draws : 0;
        pass.draws.reserve(e.draw_list.size());
        for (const auto& d : e.draw_list) {
            FrameCapture::DrawInfo draw{.key = d.key,
                                     .pipeline = d.pipeline,
                                     .vs_hash = d.vs_hash,
                                     .ps_hash = d.ps_hash,
                                     .num_indices = d.num_indices,
                                     .num_instances = d.num_instances,
                                     .first_vertex = d.first_vertex,
                                     .first_instance = d.first_instance,
                                     .pick_id = d.pick_id};
            draw.textures.reserve(d.textures.size());
            for (const auto& t : d.textures) {
                draw.textures.push_back({.address = t.address,
                                         .size = t.size,
                                         .format = t.format,
                                         .width = t.width,
                                         .height = t.height,
                                         .content_hash = t.content_hash});
            }
            pass.draws.push_back(std::move(draw));
        }
        frame->passes.push_back(std::move(pass));
    }
    {
        std::scoped_lock lock{snapshot_mutex};
        snapshot = std::move(frame);
    }
}

void Write(VAddr presented) {
    if (!write_text.load(std::memory_order_relaxed)) {
        return;
    }
    const char* dir = bb_env("BB_CAPTURE_DIR");
    const std::string path =
        std::format("{}/frame_{}.txt", dir ? dir : ".", static_cast<long long>(std::time(nullptr)));
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        std::printf("Frame capture: cannot write %s\n", path.c_str());
        return;
    }
    std::fprintf(f, "presented buffer %#llx\n", static_cast<unsigned long long>(presented));
    u32 index = 0;
    for (const auto& e : entries) {
        if (e.compute) {
            std::fprintf(f, "\n#%u COMPUTE dispatches %u, cs", index++, e.draws);
        } else {
            std::fprintf(f, "\n#%u PASS draws %u (indices %llu), vs/ps", index++, e.draws,
                         static_cast<unsigned long long>(e.indices));
        }
        for (const u64 h : e.shaders) {
            std::fprintf(f, " %016llx", static_cast<unsigned long long>(h));
        }
        std::fprintf(f, "\n");
        for (size_t i = 0; i < e.colors.size(); ++i) {
            std::fprintf(f, "  color%zu %s\n", i, Describe(e.colors[i]).c_str());
        }
        if (!e.compute) {
            std::fprintf(f, "  depth  %s\n", Describe(e.depth).c_str());
        }
        for (const auto& [t, storage] : e.sampled) {
            std::fprintf(f, "  %s %s\n", storage ? "writes " : "samples", Describe(t).c_str());
        }
        if (!e.note.empty()) {
            std::fprintf(f, "  note: %s\n", e.note.c_str());
        }
        for (const auto& b : e.buffers) {
            std::fprintf(f, "%s\n", b.c_str());
        }
    }
    std::fclose(f);
    std::printf("Frame capture: %zu passes written to %s\n", entries.size(), path.c_str());
}

void ResetRecording() {
    entries.clear();
    pending_sampled.clear();
    pending_buffers.clear();
    content_hashes.clear();
    pass_open = false;
}

} // namespace

void FrameCapture::OnFlip(VAddr presented_address) {
    last_presented.store(presented_address, std::memory_order_relaxed);
    flips.fetch_add(1, std::memory_order_release);
    static const char* trigger = bb_env("BB_CAPTURE_TRIGGER");
    if (trigger && state.load(std::memory_order_relaxed) == Idle &&
        std::filesystem::exists(trigger)) {
        std::error_code ec;
        std::filesystem::remove(trigger, ec);
        write_text.store(true, std::memory_order_relaxed);
        state.store(Armed, std::memory_order_release);
        std::printf("Frame capture: armed\n");
    }
}

void FrameCapture::Arm() {
    if (state.load(std::memory_order_relaxed) != Idle) {
        return;
    }
    write_text.store(false, std::memory_order_relaxed);
    state.store(Armed, std::memory_order_release);
    std::printf("Frame capture: armed (frame debugger)\n");
}

bool FrameCapture::IsArmed() {
    return state.load(std::memory_order_relaxed) != Idle;
}

std::shared_ptr<const FrameCapture::Frame> FrameCapture::Snapshot() {
    std::scoped_lock lock{snapshot_mutex};
    return snapshot;
}

void FrameCapture::SetFilter(Filter filter, u64 key) {
    filter_key.store(key, std::memory_order_relaxed);
    filter_mode.store(static_cast<u32>(filter), std::memory_order_release);
}

FrameCapture::Filter FrameCapture::GetFilter(u64& key) {
    const Filter filter = static_cast<Filter>(filter_mode.load(std::memory_order_acquire));
    key = filter_key.load(std::memory_order_relaxed);
    return filter;
}

bool FrameCapture::WantsDraws() {
    // Two relaxed loads: derived state kept in a third atomic would have two writers (this path
    // and SetFilter) and could stay true after the filter is turned off.
    return state.load(std::memory_order_relaxed) != Idle ||
           filter_mode.load(std::memory_order_relaxed) != static_cast<u32>(Filter::Off);
}

bool FrameCapture::ShouldSkip(u64 key) {
    const Filter filter = static_cast<Filter>(filter_mode.load(std::memory_order_acquire));
    if (filter == Filter::Off || key == 0) {
        return false;
    }
    const u64 selected = filter_key.load(std::memory_order_relaxed);
    const bool skip = filter == Filter::Hide ? key == selected : key != selected;
    if (skip) {
        // The draw's bindings were already resolved: they belong to no recorded draw now.
        pending_sampled.clear();
        pending_buffers.clear();
    }
    return skip;
}

void FrameCapture::Poll() {}

bool FrameCapture::IsDisplayBuffer(VAddr address) {
    const u32 count = display_count.load(std::memory_order_acquire);
    for (u32 i = 0; i < count; ++i) {
        if (display_list[i].load(std::memory_order_relaxed) == address) {
            return true;
        }
    }
    if (count < display_list.size()) {
        return false;
    }
    std::scoped_lock lk{display_mutex};
    return std::ranges::find(display_buffers, address) != display_buffers.end();
}

void FrameCapture::AddDisplayBuffer(VAddr address) {
    std::scoped_lock lk{display_mutex};
    if (std::ranges::find(display_buffers, address) == display_buffers.end()) {
        display_buffers.push_back(address);
        const u32 count = display_count.load(std::memory_order_relaxed);
        if (count < display_list.size()) {
            display_list[count].store(address, std::memory_order_relaxed);
            display_count.store(count + 1, std::memory_order_release);
        }
    }
}

FrameCapture::PassEvent FrameCapture::BeginPass(const VideoCore::ImageInfo* const* colors,
                                                u32 num_colors,
                                                const VideoCore::ImageInfo* depth) {
    std::vector<CaptureTarget> targets;
    bool display = false;
    {
        std::scoped_lock lk{display_mutex};
        for (u32 i = 0; i < num_colors; ++i) {
            targets.push_back(colors[i] ? ToTarget(*colors[i]) : CaptureTarget{});
            display |= colors[i] && std::ranges::find(display_buffers, colors[i]->guest_address) !=
                                        display_buffers.end();
        }
    }
    // Frame boundaries in the command stream: the pass that writes a display buffer.
    const bool new_pass = !(pass_open && !entries.empty() && !entries.back().compute &&
                            entries.back().colors == targets);
    if (display && new_pass) {
        if (!targets.empty() && targets[0].height != 0) {
            frame_aspect.store(float(targets[0].width) / float(targets[0].height),
                               std::memory_order_relaxed);
        }
        if (state.load(std::memory_order_relaxed) == Recording) {
            Publish();
            Write(last_presented.load(std::memory_order_relaxed));
            ResetRecording();
            pick_recording.store(false, std::memory_order_relaxed);
            pick_wanted.store(false, std::memory_order_relaxed);
            pick_pending_epoch = snapshot_epoch;
            // The pick's CPU copy is stale from now on; its readback arrives a few frames later.
            {
                std::scoped_lock lk{pick_mutex};
                pick_pixels.clear();
                pick_epoch = 0;
            }
            state.store(Idle, std::memory_order_release);
            return PassEvent::Ended;
        }
        ResetRecording();
        pick_recording.store(pick_wanted.exchange(false, std::memory_order_relaxed),
                             std::memory_order_relaxed);
        pick_next_id = 0;
        {
            std::scoped_lock lk{pick_mutex};
            pick_pixels.clear();
            pick_epoch = 0;
        }
        state.store(Recording, std::memory_order_release);
        return PassEvent::Started;
    }
    if (state.load(std::memory_order_relaxed) != Recording) {
        pending_sampled.clear();
        pending_buffers.clear();
        return PassEvent::None;
    }
    const CaptureTarget d = depth ? ToTarget(*depth) : CaptureTarget{};
    if (pass_open && !entries.empty() && !entries.back().compute &&
        entries.back().colors == targets && entries.back().depth == d) {
        return PassEvent::None;
    }
    entries.push_back({.compute = false, .display = display, .colors = std::move(targets), .depth = d});
    pass_open = true;
    return PassEvent::None;
}

u32 FrameCapture::Draw(u64 key, u64 pipeline, u64 vs_hash, u64 ps_hash, u32 num_indices,
                       u32 num_instances, u32 first_vertex, u32 first_instance, bool pickable) {
    if (state.load(std::memory_order_relaxed) != Recording || entries.empty() ||
        entries.back().compute) {
        return 0;
    }
    auto& e = entries.back();
    ++e.draws;
    e.indices += u64(num_indices) * std::max(num_instances, 1u);
    AddShader(e, vs_hash);
    AddShader(e, ps_hash);
    DrawRecord draw{.key = key,
                    .pipeline = pipeline,
                    .vs_hash = vs_hash,
                    .ps_hash = ps_hash,
                    .num_indices = num_indices,
                    .num_instances = num_instances,
                    .first_vertex = first_vertex,
                    .first_instance = first_instance};
    for (const auto& [target, storage] : pending_sampled) {
        if (storage) {
            continue; // draws' sampled inputs only (storage images are listed with the pass)
        }
        if (std::ranges::find(draw.textures, target) == draw.textures.end()) {
            draw.textures.push_back(target);
        }
    }
    u32 pick_id = 0;
    if (pick_recording.load(std::memory_order_relaxed) && pickable && pick_next_id != ~u32{0}) {
        pick_id = ++pick_next_id;
        draw.pick_id = pick_id;
    }
    e.draw_list.push_back(std::move(draw));
    AddSampled(e);
    AddBuffers(e);
    return pick_id;
}

void FrameCapture::Dispatch(u64 cs_hash, u32 x, u32 y, u32 z) {
    if (state.load(std::memory_order_relaxed) != Recording) {
        pending_sampled.clear();
        pending_buffers.clear();
        return;
    }
    if (!entries.empty() && entries.back().compute && !entries.back().shaders.empty() &&
        entries.back().shaders[0] == cs_hash) {
        ++entries.back().draws;
    } else {
        entries.push_back({.compute = true, .draws = 1, .shaders = {cs_hash}});
        entries.back().note = std::format("groups {}x{}x{}", x, y, z);
    }
    AddSampled(entries.back());
    AddBuffers(entries.back());
    pass_open = false;
}

void FrameCapture::Buffer(u64 stage_hash, u32 slot, VAddr address, const void* data, u64 size) {
    const u64 bytes = std::min<u64>(size, 1024) & ~u64(3);
    std::string out = std::format("  buffer stage {:016x} slot {} at {:#x} size {}:", stage_hash,
                                  slot, address, size);
    const auto* words = static_cast<const float*>(data);
    for (u64 i = 0; i < bytes / 4; ++i) {
        if (i % 8 == 0) {
            out += std::format("\n    [{:3}]", i);
        }
        out += std::format(" {:12.6g}", words[i]);
    }
    pending_buffers.push_back(std::move(out));
}

void FrameCapture::Sampled(const VideoCore::ImageInfo& info, bool storage) {
    if (state.load(std::memory_order_relaxed) != Recording) {
        return;
    }
    if (pending_sampled.size() < 64) {
        CaptureTarget target = ToTarget(info);
        target.content_hash = ContentHash(info);
        pending_sampled.emplace_back(target, storage);
    }
}

void FrameCapture::Pending(std::string text) {
    if (pending_buffers.size() < 64) {
        pending_buffers.push_back(std::move(text));
    }
}

void FrameCapture::Note(const char* text) {
    if (!entries.empty()) {
        entries.back().note += text;
    }
}

void FrameCapture::ArmPick() {
    pick_wanted.store(true, std::memory_order_relaxed);
}

void FrameCapture::CancelPick() {
    pick_wanted.store(false, std::memory_order_relaxed);
    pick_recording.store(false, std::memory_order_relaxed);
}

bool FrameCapture::PickRequested() {
    return pick_wanted.load(std::memory_order_relaxed) ||
           pick_recording.load(std::memory_order_relaxed);
}

bool FrameCapture::PickRecording() {
    return pick_recording.load(std::memory_order_relaxed);
}

bool FrameCapture::PickPixel(u32 x, u32 y, u32& id) {
    std::scoped_lock lk{pick_mutex};
    if (pick_pixels.empty() || x >= pick_width || y >= pick_height) {
        return false;
    }
    id = pick_pixels[size_t(y) * pick_width + x];
    return true;
}

u32 FrameCapture::PickWidth() {
    std::scoped_lock lk{pick_mutex};
    return pick_width;
}

u32 FrameCapture::PickHeight() {
    std::scoped_lock lk{pick_mutex};
    return pick_height;
}

u64 FrameCapture::PickEpoch() {
    std::scoped_lock lk{pick_mutex};
    return pick_epoch;
}

float FrameCapture::FrameAspect() {
    return frame_aspect.load(std::memory_order_relaxed);
}

u64 FrameCapture::PendingPickEpoch() {
    return pick_pending_epoch;
}

void FrameCapture::PublishPickPixels(std::vector<u32>&& pixels, u32 width, u32 height, u64 epoch) {
    std::scoped_lock lk{pick_mutex};
    pick_pixels = std::move(pixels);
    pick_width = width;
    pick_height = height;
    pick_epoch = epoch;
}

} // namespace Vulkan
