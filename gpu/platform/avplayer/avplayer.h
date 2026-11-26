// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the guest ABI of libSceAvPlayer, described from how our runtime and the games use it.
// A game hands the library an MP4 source and allocator/file/event callbacks; the library demuxes
// and decodes the tracks and delivers NV12 video and 16-bit PCM audio in guest buffers. The game
// reads the result through the plain-old-data structures below, so their size and field offsets
// are the contract, not their C++ names.
#pragma once

#include <cstdarg>
#include <cstddef>

#include "platform/ps4_core_api.h"

namespace Core::Loader {
class SymbolsResolver;
}

namespace BbAvPlayer {

// ---- Source selection (sceAvPlayerAddSourceEx) -----------------------------------------------

/// How the game names a source: the only kind we accept is a URI.
enum class SourceKind : u32 {
    Address = 0,
};

struct SourceAddress {
    const char* text;
    u32 length;
};

/// The container guessed from the address; the runtime treats 0 as "read the extension".
enum class SourceFormat : u32 {
    Unknown = 0,
    Mp4 = 1,
    Hls = 8,
};

struct SourceRequest {
    SourceAddress address;
    u8 pad0[64];
    SourceFormat format;
    u8 pad1[44];
};

// ---- Track description (sceAvPlayerGetStreamInfo) --------------------------------------------

enum class TrackKind : u32 {
    Video = 0,
    Audio = 1,
    Subtitles = 2,
    Unknown = 3,
};

struct AudioTrack {
    u16 channels;
    u8 pad0[2];
    u32 sample_rate;
    u32 byte_count;
    char language[4];
};

struct VideoTrack {
    u32 width;
    u32 height;
    f32 aspect;
    char language[4];
};

struct SubtitleRect {
    u16 top;
    u16 left;
    u16 bottom;
    u16 right;
};

struct SubtitleTrack {
    char language[4];
    u16 text_size;
    u16 font_size;
    SubtitleRect rect;
};

union TrackDetails {
    u8 raw[16];
    AudioTrack audio;
    VideoTrack video;
    SubtitleTrack subtitles;
};

/// One frame handed to the game: a guest buffer, its time and the track's current format.
struct FrameInfo {
    u8* data;
    u8 pad0[4];
    u64 time_ms;
    TrackDetails details;
};

struct TrackInfo {
    TrackKind kind;
    u8 pad0[4];
    TrackDetails details;
    u64 duration_ms;
    u64 start_ms;
};

// ---- Extended frame description (sceAvPlayerGetVideoDataEx) ----------------------------------

struct AudioTrackEx {
    u16 channels;
    u8 pad0[2];
    u32 sample_rate;
    u32 byte_count;
    u8 language[4];
    u8 pad1[64];
};

struct VideoTrackEx {
    u32 width;
    u32 height;
    f32 aspect;
    u8 language[4];
    u32 framerate;
    u32 crop_left;
    u32 crop_right;
    u32 crop_top;
    u32 crop_bottom;
    u32 pitch;
    u8 luma_bits;
    u8 chroma_bits;
    bool full_range;
    u8 pad0[37];
};

struct SubtitleTrackEx {
    u8 language[4];
    u8 pad0[12];
    u8 pad1[64];
};

union TrackDetailsEx {
    AudioTrackEx audio;
    VideoTrackEx video;
    SubtitleTrackEx subtitles;
    u8 raw[80];
};

struct FrameInfoEx {
    void* data;
    u8 pad0[4];
    u64 time_ms;
    TrackDetailsEx details;
};

// ---- The game's callbacks --------------------------------------------------------------------

using AllocateCallback = void* PS4_SYSV_ABI (*)(void* self, u32 align, u32 size);
using ReleaseCallback = void PS4_SYSV_ABI (*)(void* self, void* block);
using AllocateTextureCallback = void* PS4_SYSV_ABI (*)(void* self, u32 align, u32 size);
using ReleaseTextureCallback = void PS4_SYSV_ABI (*)(void* self, void* block);

/// Where decoded frames live: the game owns the memory and frees it through these four hooks.
struct AllocatorHooks {
    void* self;
    AllocateCallback allocate;
    ReleaseCallback release;
    AllocateTextureCallback allocate_texture;
    ReleaseTextureCallback release_texture;
};

using OpenFileCallback = s32 PS4_SYSV_ABI (*)(void* self, const char* path);
using CloseFileCallback = s32 PS4_SYSV_ABI (*)(void* self);
using ReadAtCallback = s32 PS4_SYSV_ABI (*)(void* self, u8* out, u64 offset, u32 size);
using FileSizeCallback = u64 PS4_SYSV_ABI (*)(void* self);

/// An alternative to the runtime's own file access (the game's virtual file system).
struct FileHooks {
    void* self;
    OpenFileCallback open;
    CloseFileCallback close;
    ReadAtCallback read_at;
    FileSizeCallback size;
};

enum class PlayerEvent : u32 {
    Stopped = 0x01,
    Ready = 0x02,
    Playing = 0x03,
    Paused = 0x04,
    Buffering = 0x05,
    Subtitle = 0x10,
    Warning = 0x20,
    Encryption = 0x30,
    DrmFailure = 0x40,
};

using EventCallback = void PS4_SYSV_ABI (*)(void* self, PlayerEvent event, s32 source_id,
                                            void* payload);

struct EventHooks {
    void* self;
    EventCallback handler;
};

// ---- Setup (sceAvPlayerInit, sceAvPlayerInitEx, sceAvPlayerPostInit) --------------------------

enum class DebugLevel : u32 {
    Silent = 0,
    Info = 1,
    Warnings = 2,
    Verbose = 3,
};

struct InitData {
    AllocatorHooks allocator;
    FileHooks files;
    EventHooks events;
    DebugLevel debug;
    u32 base_priority;
    s32 video_buffers;
    bool autostart;
    u8 pad0[3];
    const char* language;
};

struct InitDataEx {
    size_t size;
    AllocatorHooks allocator;
    FileHooks files;
    EventHooks events;
    const char* language;
    DebugLevel debug;
    u32 audio_priority;
    u32 audio_affinity;
    u32 video_priority;
    u32 video_affinity;
    u32 demux_priority;
    u32 demux_affinity;
    u32 controller_priority;
    u32 controller_affinity;
    u32 http_priority;
    u32 http_affinity;
    u32 file_priority;
    u32 file_affinity;
    s32 video_buffers;
    bool autostart;
    u8 pad0[3];
};

/// The decoder choice the game asks for; we always decode in software with FFmpeg.
enum class VideoDecoder : u32 {
    Automatic = 0,
    Reserved1 = 1,
    Software = 2,
    Software2 = 3,
};

enum class AudioDecoder : u32 {
    Automatic = 0,
    Reserved1 = 1,
    Reserved2 = 2,
};

struct DecoderChoice {
    union {
        VideoDecoder video;
        AudioDecoder audio;
        u8 raw[4];
    } codec;
    union {
        struct {
            s32 affinity;
            s32 priority;
            u8 pipeline_depth;
            u8 compute_pipe;
            u8 compute_queue;
            u8 interlaced;
            u8 pad[16];
        } software_avc;
        struct {
            u8 channel_order;
            u8 pad[27];
        } aac;
        u8 raw[28];
    } options;
};

struct HttpHandles {
    u32 http;
    u32 ssl;
};

struct PostInitData {
    u32 demux_buffer_size;
    DecoderChoice video;
    DecoderChoice audio;
    HttpHandles http;
    u8 pad0[56];
};

/// sceAvPlayerSetAvSyncMode: follow the audio clock, or give frames as soon as they are decoded.
enum class SyncPolicy : u32 {
    FollowClock = 0,
    FreeRun = 1,
};

using LogCallback = int PS4_SYSV_ABI (*)(void* self, const char* format, va_list args);

class Player;

void RegisterLib(Core::Loader::SymbolsResolver* sym);

// ---- Layout contract -------------------------------------------------------------------------
// The game and the runtime exchange these records through guest memory. The values below are the
// ABI the pre-rewrite header had (SysV x86-64); keep them when renaming or moving fields.

static_assert(sizeof(SourceAddress) == 16);
static_assert(offsetof(SourceAddress, text) == 0);
static_assert(offsetof(SourceAddress, length) == 8);

static_assert(sizeof(SourceFormat) == 4);
static_assert(static_cast<u32>(SourceKind::Address) == 0);
static_assert(static_cast<u32>(SourceFormat::Unknown) == 0);
static_assert(static_cast<u32>(SourceFormat::Mp4) == 1);
static_assert(static_cast<u32>(SourceFormat::Hls) == 8);
static_assert(sizeof(SourceRequest) == 128);
static_assert(offsetof(SourceRequest, address) == 0);
static_assert(offsetof(SourceRequest, pad0) == 16);
static_assert(offsetof(SourceRequest, format) == 80);
static_assert(offsetof(SourceRequest, pad1) == 84);

static_assert(sizeof(TrackKind) == 4);
static_assert(static_cast<u32>(TrackKind::Video) == 0);
static_assert(static_cast<u32>(TrackKind::Audio) == 1);
static_assert(static_cast<u32>(TrackKind::Subtitles) == 2);
static_assert(static_cast<u32>(TrackKind::Unknown) == 3);
static_assert(sizeof(AudioTrack) == 16);
static_assert(offsetof(AudioTrack, channels) == 0);
static_assert(offsetof(AudioTrack, sample_rate) == 4);
static_assert(offsetof(AudioTrack, byte_count) == 8);
static_assert(offsetof(AudioTrack, language) == 12);

static_assert(sizeof(VideoTrack) == 16);
static_assert(offsetof(VideoTrack, width) == 0);
static_assert(offsetof(VideoTrack, height) == 4);
static_assert(offsetof(VideoTrack, aspect) == 8);
static_assert(offsetof(VideoTrack, language) == 12);

static_assert(sizeof(SubtitleRect) == 8);
static_assert(offsetof(SubtitleRect, top) == 0);
static_assert(offsetof(SubtitleRect, left) == 2);
static_assert(offsetof(SubtitleRect, bottom) == 4);
static_assert(offsetof(SubtitleRect, right) == 6);

static_assert(sizeof(SubtitleTrack) == 16);
static_assert(offsetof(SubtitleTrack, language) == 0);
static_assert(offsetof(SubtitleTrack, text_size) == 4);
static_assert(offsetof(SubtitleTrack, rect) == 8);

static_assert(sizeof(TrackDetails) == 16);
static_assert(offsetof(TrackDetails, audio) == 0);
static_assert(offsetof(TrackDetails, video) == 0);
static_assert(offsetof(TrackDetails, subtitles) == 0);

static_assert(sizeof(FrameInfo) == 40);
static_assert(offsetof(FrameInfo, data) == 0);
static_assert(offsetof(FrameInfo, pad0) == 8);
static_assert(offsetof(FrameInfo, time_ms) == 16);
static_assert(offsetof(FrameInfo, details) == 24);

static_assert(sizeof(TrackInfo) == 40);
static_assert(offsetof(TrackInfo, kind) == 0);
static_assert(offsetof(TrackInfo, pad0) == 4);
static_assert(offsetof(TrackInfo, details) == 8);
static_assert(offsetof(TrackInfo, duration_ms) == 24);
static_assert(offsetof(TrackInfo, start_ms) == 32);

static_assert(sizeof(AudioTrackEx) == 80);
static_assert(offsetof(AudioTrackEx, channels) == 0);
static_assert(offsetof(AudioTrackEx, sample_rate) == 4);
static_assert(offsetof(AudioTrackEx, byte_count) == 8);
static_assert(offsetof(AudioTrackEx, language) == 12);
static_assert(offsetof(AudioTrackEx, pad1) == 16);

static_assert(sizeof(VideoTrackEx) == 80);
static_assert(offsetof(VideoTrackEx, width) == 0);
static_assert(offsetof(VideoTrackEx, height) == 4);
static_assert(offsetof(VideoTrackEx, aspect) == 8);
static_assert(offsetof(VideoTrackEx, language) == 12);
static_assert(offsetof(VideoTrackEx, framerate) == 16);
static_assert(offsetof(VideoTrackEx, crop_left) == 20);
static_assert(offsetof(VideoTrackEx, crop_right) == 24);
static_assert(offsetof(VideoTrackEx, crop_top) == 28);
static_assert(offsetof(VideoTrackEx, crop_bottom) == 32);
static_assert(offsetof(VideoTrackEx, pitch) == 36);
static_assert(offsetof(VideoTrackEx, luma_bits) == 40);
static_assert(offsetof(VideoTrackEx, chroma_bits) == 41);
static_assert(offsetof(VideoTrackEx, full_range) == 42);
static_assert(offsetof(VideoTrackEx, pad0) == 43);

static_assert(sizeof(SubtitleTrackEx) == 80);
static_assert(offsetof(SubtitleTrackEx, language) == 0);
static_assert(offsetof(SubtitleTrackEx, pad0) == 4);
static_assert(offsetof(SubtitleTrackEx, pad1) == 16);

static_assert(sizeof(TrackDetailsEx) == 80);
static_assert(offsetof(TrackDetailsEx, audio) == 0);
static_assert(offsetof(TrackDetailsEx, video) == 0);
static_assert(offsetof(TrackDetailsEx, subtitles) == 0);

static_assert(sizeof(FrameInfoEx) == 104);
static_assert(offsetof(FrameInfoEx, data) == 0);
static_assert(offsetof(FrameInfoEx, pad0) == 8);
static_assert(offsetof(FrameInfoEx, time_ms) == 16);
static_assert(offsetof(FrameInfoEx, details) == 24);

static_assert(sizeof(AllocatorHooks) == 40);
static_assert(offsetof(AllocatorHooks, self) == 0);
static_assert(offsetof(AllocatorHooks, allocate) == 8);
static_assert(offsetof(AllocatorHooks, release) == 16);
static_assert(offsetof(AllocatorHooks, allocate_texture) == 24);
static_assert(offsetof(AllocatorHooks, release_texture) == 32);

static_assert(sizeof(FileHooks) == 40);
static_assert(offsetof(FileHooks, self) == 0);
static_assert(offsetof(FileHooks, open) == 8);
static_assert(offsetof(FileHooks, close) == 16);
static_assert(offsetof(FileHooks, read_at) == 24);
static_assert(offsetof(FileHooks, size) == 32);

static_assert(sizeof(PlayerEvent) == 4);
static_assert(static_cast<u32>(PlayerEvent::Stopped) == 0x01);
static_assert(static_cast<u32>(PlayerEvent::Ready) == 0x02);
static_assert(static_cast<u32>(PlayerEvent::Playing) == 0x03);
static_assert(static_cast<u32>(PlayerEvent::Paused) == 0x04);
static_assert(static_cast<u32>(PlayerEvent::Buffering) == 0x05);
static_assert(static_cast<u32>(PlayerEvent::Subtitle) == 0x10);
static_assert(static_cast<u32>(PlayerEvent::Warning) == 0x20);
static_assert(static_cast<u32>(PlayerEvent::Encryption) == 0x30);
static_assert(static_cast<u32>(PlayerEvent::DrmFailure) == 0x40);
static_assert(sizeof(EventHooks) == 16);
static_assert(offsetof(EventHooks, self) == 0);
static_assert(offsetof(EventHooks, handler) == 8);

static_assert(sizeof(DebugLevel) == 4);
static_assert(static_cast<u32>(DebugLevel::Silent) == 0);
static_assert(static_cast<u32>(DebugLevel::Info) == 1);
static_assert(static_cast<u32>(DebugLevel::Warnings) == 2);
static_assert(static_cast<u32>(DebugLevel::Verbose) == 3);
static_assert(sizeof(InitData) == 120);
static_assert(offsetof(InitData, allocator) == 0);
static_assert(offsetof(InitData, files) == 40);
static_assert(offsetof(InitData, events) == 80);
static_assert(offsetof(InitData, debug) == 96);
static_assert(offsetof(InitData, base_priority) == 100);
static_assert(offsetof(InitData, video_buffers) == 104);
static_assert(offsetof(InitData, autostart) == 108);
static_assert(offsetof(InitData, pad0) == 109);
static_assert(offsetof(InitData, language) == 112);

static_assert(sizeof(InitDataEx) == 176);
static_assert(offsetof(InitDataEx, size) == 0);
static_assert(offsetof(InitDataEx, allocator) == 8);
static_assert(offsetof(InitDataEx, files) == 48);
static_assert(offsetof(InitDataEx, events) == 88);
static_assert(offsetof(InitDataEx, language) == 104);
static_assert(offsetof(InitDataEx, debug) == 112);
static_assert(offsetof(InitDataEx, audio_priority) == 116);
static_assert(offsetof(InitDataEx, audio_affinity) == 120);
static_assert(offsetof(InitDataEx, video_priority) == 124);
static_assert(offsetof(InitDataEx, video_affinity) == 128);
static_assert(offsetof(InitDataEx, demux_priority) == 132);
static_assert(offsetof(InitDataEx, demux_affinity) == 136);
static_assert(offsetof(InitDataEx, controller_priority) == 140);
static_assert(offsetof(InitDataEx, controller_affinity) == 144);
static_assert(offsetof(InitDataEx, http_priority) == 148);
static_assert(offsetof(InitDataEx, http_affinity) == 152);
static_assert(offsetof(InitDataEx, file_priority) == 156);
static_assert(offsetof(InitDataEx, file_affinity) == 160);
static_assert(offsetof(InitDataEx, video_buffers) == 164);
static_assert(offsetof(InitDataEx, autostart) == 168);
static_assert(offsetof(InitDataEx, pad0) == 169);

static_assert(sizeof(VideoDecoder) == 4);
static_assert(static_cast<u32>(VideoDecoder::Automatic) == 0);
static_assert(static_cast<u32>(VideoDecoder::Reserved1) == 1);
static_assert(static_cast<u32>(VideoDecoder::Software) == 2);
static_assert(static_cast<u32>(VideoDecoder::Software2) == 3);
static_assert(sizeof(AudioDecoder) == 4);
static_assert(static_cast<u32>(AudioDecoder::Automatic) == 0);
static_assert(static_cast<u32>(AudioDecoder::Reserved1) == 1);
static_assert(static_cast<u32>(AudioDecoder::Reserved2) == 2);
static_assert(sizeof(DecoderChoice) == 32);
static_assert(offsetof(DecoderChoice, codec) == 0);
static_assert(offsetof(DecoderChoice, options) == 4);
static_assert(offsetof(DecoderChoice, options.software_avc) == 4);
static_assert(offsetof(DecoderChoice, options.software_avc.affinity) == 4);
static_assert(offsetof(DecoderChoice, options.software_avc.priority) == 8);
static_assert(offsetof(DecoderChoice, options.software_avc.pipeline_depth) == 12);
static_assert(offsetof(DecoderChoice, options.software_avc.compute_pipe) == 13);
static_assert(offsetof(DecoderChoice, options.software_avc.compute_queue) == 14);
static_assert(offsetof(DecoderChoice, options.software_avc.interlaced) == 15);
static_assert(offsetof(DecoderChoice, options.aac) == 4);
static_assert(offsetof(DecoderChoice, options.aac.channel_order) == 4);

static_assert(sizeof(HttpHandles) == 8);
static_assert(offsetof(HttpHandles, http) == 0);
static_assert(offsetof(HttpHandles, ssl) == 4);

static_assert(sizeof(PostInitData) == 132);
static_assert(offsetof(PostInitData, demux_buffer_size) == 0);
static_assert(offsetof(PostInitData, video) == 4);
static_assert(offsetof(PostInitData, audio) == 36);
static_assert(offsetof(PostInitData, http) == 68);
static_assert(offsetof(PostInitData, pad0) == 76);

static_assert(sizeof(SyncPolicy) == 4);
static_assert(static_cast<u32>(SyncPolicy::FollowClock) == 0);
static_assert(static_cast<u32>(SyncPolicy::FreeRun) == 1);

} // namespace BbAvPlayer
