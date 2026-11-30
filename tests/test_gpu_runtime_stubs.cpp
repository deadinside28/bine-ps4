// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <cstddef>
#include <setjmp.h>
// Renderer tests have no guest process. Clock/host-thread services work; guest accesses abort.
extern "C" {
// __thread as the GPU library declares it: on macOS a C++ thread_local is exported only through
// its wrapper function, and libbbgpu binds the variable itself when it loads.
__thread sigjmp_buf* runtime_fault_recover = nullptr;
uint64_t runtime_disabled_optimizations = 0;
uint64_t runtime_experiment_bits = 0;
// Renderer tests have no guest process. A test may install its own guest memory (the mods SDK's
// interpreter test): otherwise the entry points abort as before.
int (*bb_test_memory_is_mapped)(uintptr_t, uint64_t) = nullptr;
void (*bb_test_memory_read_backing)(uintptr_t, void*, uint64_t) = nullptr;
int (*bb_test_memory_region)(uintptr_t, uintptr_t*, uintptr_t*, int*) = nullptr;
uint64_t bb_test_memory_generation = 0;
// A test that wants a range to read as write-trapped (ChunkEpoch::Trapped) sets this.
int bb_test_trap_covered = 0;
uint64_t runtime_tsc_frequency() { return 1000000000; }
// The runtime's memory entry points the GPU library gained since (no guest: never reached, or
// registrations that do nothing here).
void* runtime_extra_direct_map(uint64_t, uint64_t) { std::abort(); }
const char* runtime_file_user_dir() { return "."; }
void* runtime_low_map(size_t, int) { std::abort(); }
int runtime_memory_commit(uint64_t, uint64_t) { std::abort(); }
int runtime_memory_commit_ahead(uint64_t, uint64_t) { std::abort(); }
int runtime_memory_decommit(uint64_t, uint64_t) { std::abort(); }
int runtime_memory_deferred(uint64_t*, uint64_t*) { return 0; }
void runtime_memory_discard_direct(uint64_t, uint64_t) {}
void runtime_memory_note_pinned(uint64_t, uint64_t) {}
int runtime_memory_pool_fd() { return -1; }
void runtime_memory_set_grow(void*) {}
void runtime_memory_set_guest_chunk_free(void (*)(uint64_t, uint64_t)) {}
void runtime_memory_set_guest_chunk_private(void*) {}
void runtime_memory_set_guest_lazy(int) {}
void runtime_memory_set_host_only_allocations(uint64_t) {}
void runtime_memory_trap_stats(uint64_t* w, uint64_t* a, uint64_t* c, uint64_t* b) {
    if (w) *w = 0;
    if (a) *a = 0;
    if (c) *c = 0;
    if (b) *b = 0;
}
int runtime_savedata_active_slot(char*, size_t) { return -1; }
int runtime_file_translate(const char*, char*, size_t) { std::abort(); }
uint64_t runtime_memory_clamp(uintptr_t, uint64_t) { std::abort(); }
uint64_t runtime_process_time_us() { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int runtime_memory_region(uintptr_t a, uintptr_t* start, uintptr_t* end, int* mapped) {
    if (bb_test_memory_region) return bb_test_memory_region(a, start, end, mapped);
    std::abort();
}
int runtime_memory_is_mapped(uintptr_t a, uint64_t s) {
    if (bb_test_memory_is_mapped) return bb_test_memory_is_mapped(a, s);
    std::abort();
}
void runtime_memory_set_gpu_hooks(void (*)(uintptr_t, uint64_t),
    void (*)(uintptr_t, uint64_t), void (*)(uintptr_t, uint64_t)) { std::abort(); }
void runtime_thread_attach_host(const char*) {}
void runtime_memory_gpu_protect(uintptr_t, uint64_t, int, int) { std::abort(); }
void runtime_restart() { std::abort(); }
uint64_t runtime_process_time_counter() { return runtime_process_time_us() * 1000; }
int32_t* runtime_errno() { std::abort(); }
int runtime_memory_write_backing(uintptr_t, const void*, uint64_t) { std::abort(); }
void runtime_memory_read_backing(uintptr_t a, void* d, uint64_t s) {
    if (bb_test_memory_read_backing) { bb_test_memory_read_backing(a, d, s); return; }
    std::abort();
}
const uint64_t* runtime_memory_generation() { return &bb_test_memory_generation; }
void runtime_memory_note_write(uintptr_t, uint64_t) { std::abort(); }
void runtime_memory_set_note_write_hook(void (*)(uintptr_t, uint64_t)) {}
void runtime_memory_set_cpu_write_hook(void (*)(uintptr_t, uint64_t)) {}
void runtime_memory_set_write_watch(uintptr_t, uint64_t, int) { std::abort(); }
void runtime_memory_set_guest_chunk_allocator(int (*)(uint64_t, uint64_t)) {}
void runtime_memory_set_guest_chunk_whole(int) {}
int runtime_memory_vma_info(uintptr_t, int*, int*, uintptr_t*) { std::abort(); }
void runtime_memory_trap(uintptr_t, uint64_t, unsigned, int) { std::abort(); }
unsigned runtime_memory_trap_reasons(uintptr_t) { std::abort(); }
void runtime_memory_set_chunk_bump_hook(void (*)(uintptr_t, uint64_t)) {}
int runtime_memory_trap_covered(uintptr_t, uint64_t) { return bb_test_trap_covered; }
int runtime_memory_direct_phys(uintptr_t, uint64_t*, uintptr_t*) { std::abort(); }
void* runtime_memory_backing_pointer(uint64_t) { std::abort(); }
uintptr_t runtime_memory_resolve(const char*) { std::abort(); }
void runtime_wait_report(double) {}
void runtime_sleep_stats(uint64_t* calls, uint64_t* ns) { *calls = 0; *ns = 0; }
uint64_t runtime_heap_growths() { return 0; }
}
// Input prompts and reverse-engineering watches (no pad, no game files here).
extern "C" {
int runtime_pad_prompt_device() { return 0; }
unsigned runtime_pad_prompt_generation() { return 0; }
int runtime_pad_mouse_look() { return 0; }
int runtime_pad_prompt(const char*, int, char*, int) { return 0; }
int runtime_file_host_path(const char*, char*, size_t) { return -1; }
void runtime_re_watch(uint64_t) {}
void runtime_re_watch_now(uint64_t) {}
void runtime_re_watch_write_now(uint64_t) {}
void runtime_re_watch_report() {}
}
