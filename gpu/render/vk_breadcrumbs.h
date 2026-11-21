// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: GPU breadcrumbs, to name the command a GPU hang (ring timeout, then device lost) is
// stuck in. Each scheduler is a stream: its draws, dispatches and our own passes are numbered in
// recording order, and the GPU writes 2n before command n and 2n+1 after it into a host-visible
// buffer (VK_AMD_buffer_marker at the bottom of the pipe: written once all earlier work of the
// queue has finished). On device lost the last value says which command never finished, and the
// notes kept here say what it was. BB_BREADCRUMBS=0 turns them off.
#pragma once

#include "common/types.h"
#include "vulkan/vk_common.h"

namespace Vulkan {
class Instance;
}

namespace Vulkan::Breadcrumbs {

enum class Kind : u8 {
    Pass,
    Draw,
    DrawIndexed,
    DrawIndirect,
    Dispatch,
    DispatchIndirect,
    Internal ///< BB_INTERNAL_CRUMBS: our copies, clears, barrier batches, internal dispatches
};

/// BB_PASS_TRACE: one attachment of a render pass, as recorded (BB_PASS_TRACE, see NotePass).
struct PassAttachmentTrace {
    u64 view = 0; ///< VkImageView
    u64 address = 0; ///< guest address of the image the view belonged to
    u64 image_uid = 0;
    u64 htile = 0;
    u64 cmask = 0;
    u64 fmask = 0;
    u32 guest_size = 0;
    u32 format = 0; ///< vk::Format
    u32 width = 0;
    u32 height = 0;
    u32 depth = 0;
    u32 usage = 0; ///< VkImageUsageFlags
    u32 layout = 0; ///< the pass's imageLayout
    u32 created_pass = 0;
    u32 freed_pass = 0;
    u16 samples = 1;
    u8 load = 0; ///< vk::AttachmentLoadOp
    u8 store = 0; ///< vk::AttachmentStoreOp
    u8 stencil_load = 0;
    u8 known = 0; ///< the view was registered
    u8 freed = 0; ///< it was destroyed since
    u8 reused = 0; ///< its handle was destroyed and created again
};

/// BB_PASS_TRACE: what a render pass was recorded with. The GPU stops at the pass begin now
/// (a ring timeout with no VM fault), so the report names the attachments and whether the image
/// behind a view was freed or its handle reused while the recorded commands still named it.
struct PassTrace {
    PassAttachmentTrace colors[8];
    PassAttachmentTrace depth;
    u16 width = 0;
    u16 height = 0;
    u16 layers = 0;
    u32 pass_tick = 0; ///< the registry's pass counter when the pass was noted
    u8 num_colors = 0;
    u8 resumed = 0; ///< a cut resumed the pass: it loads, nothing clears again
    u8 mixed = 0; ///< inline draws and executeCommands share the instance
    u8 secondary_contents = 0;
};

struct Crumb {
    Kind kind = Kind::Pass;
    const char* name = nullptr; ///< our passes: a string literal
    u64 hash[2]{};              ///< guest shaders: vertex and pixel, or compute
    u64 program[2]{};           ///< their code in guest memory
    u64 address = 0;            ///< indirect arguments
    u32 count[3]{};             ///< indices or vertices and instances, or groups
    u32 args_slot = ~0u;        ///< indirect dispatches: where the GPU copies its arguments
    u32 pass_info = ~0u;        ///< a PassTrace kept by NotePass (BB_PASS_TRACE)
    /// Draws: guest memory the draw reads (index buffer 'i', vertex streams 'v', shader
    /// buffers 'b', textures 't' with size 0), for the report of a stuck draw.
    static constexpr u32 MaxReads = 8;
    u64 reads[MaxReads]{};
    u32 read_sizes[MaxReads]{};
    char read_kinds[MaxReads]{};
    u64 bytes = 0; ///< internal: the size of the copy/clear the crumb names
};

/// A stream for a new scheduler (`name` a string literal); the first call creates the buffer.
u32 NewStream(const Instance& instance, const char* name);
[[nodiscard]] bool Enabled() noexcept;
/// Per-draw breadcrumbs (`BB_DRAW_BREADCRUMBS=1` or `BB_BREADCRUMBS=draws`); default off so
/// direct draws do not emit two `eBottomOfPipe` markers per draw and can coalesce into multi-draw.
[[nodiscard]] bool DrawCrumbsEnabled() noexcept;
/// `BB_INTERNAL_CRUMBS=1`: crumbs on our own copies, clears, barrier batches, internal dispatches
/// and the end of every command stream, so a hang between two command crumbs names the command
/// it is stuck in (with BB_DRAW_BREADCRUMBS the pass crumbs are off and the gap was unnamed).
[[nodiscard]] bool InternalCrumbsEnabled() noexcept;
/// Recording side, in command order: numbers the next command of `stream`.
u32 Note(u32 stream, const Crumb& crumb);
/// BB_PASS_TRACE: keeps a render pass description for the hang report (Crumb::pass_info).
u32 NotePass(const PassTrace& pass);
/// Recorded right before (`after` false) and right after the command numbered `id`.
void Mark(vk::CommandBuffer cmdbuf, u32 stream, u32 id, bool after);
/// Indirect dispatches: a slot of a host-visible buffer for the arguments the GPU reads (the
/// report and the statistics show them), ~0u when off. CopyArgs is recorded before the dispatch.
u32 ArgsSlot();
void CopyArgs(vk::CommandBuffer cmdbuf, vk::Buffer args, u64 offset, u32 slot);
/// Device lost: prints, per stream, the command the GPU did not finish and what it was.
void ReportDeviceLost(const char* where);
/// The same report, once, while the GPU has not finished submitted work for a long time (no
/// device lost yet: a reset may never come, or the waiting thread would not see it).
void ReportStuck(const char* where);
/// A stall report (no guest submissions): the same, repeated while the marker still has unfinished
/// work (up to 16 times a process), so a stall before the real hang does not use up the report.
/// A recorded command the GPU has not finished may not be submitted yet: the report names it as
/// recorded, not as executed.
void ReportUnfinished(const char* where);
/// Frame statistics: per stream, the commands noted and how many the GPU has yet to finish.
void PrintProgress();

/// Breadcrumbs around what is recorded on `cmdbuf` right here (not deferred) in the scope.
class Scope {
public:
    Scope(vk::CommandBuffer cmdbuf_, u32 stream_, const char* name)
        : cmdbuf{cmdbuf_}, stream{stream_} {
        if (Enabled()) {
            id = Note(stream, {.name = name});
            Mark(cmdbuf, stream, id, false);
        }
    }
    ~Scope() {
        if (id) {
            Mark(cmdbuf, stream, id, true);
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    vk::CommandBuffer cmdbuf;
    u32 stream;
    u32 id = 0;
};

} // namespace Vulkan::Breadcrumbs
