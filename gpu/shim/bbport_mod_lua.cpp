// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: the Lua mods SDK (docs/MODDING.md). One Lua state per mod, one mutex around it: a hook
// may run on any game thread, and a script reload replaces the state between calls. Hooks are
// the port's native detours (bbport_guest_code_hooks): the replaced prologue is decoded so the
// trampoline copies whole instructions, and the Lua function runs before the game's function.
#include "bbport_mod_lua.h"

#include "bb_env.h"
#include "bbport_guest_code_hooks.h"
#include "bbport_mod_sig.h"
#include "common/decoder.h"
#include "common/types.h"
#include "game_profile.h"
#include "shader/v2/inject.h"
#include "upscale/v2_camera_tracker.h"

#include "../../src/mod_api.h"

// Lua's headers have no extern "C" guards of their own (lua.h is a C header).
extern "C" {
#include <lauxlib.h>
#include <lua.h>
#include <lualib.h>
}

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" {
// runtime_memory.c: the game's memory, as the GPU side queries it.
int runtime_memory_is_mapped(uintptr_t address, uint64_t size);
void runtime_memory_read_backing(uintptr_t address, void* data, uint64_t size);
// runtime_mods.c: the applied mods and their folders. Weak: GPU tools link libbbgpu alone.
__attribute__((weak)) int runtime_mods_count(void);
__attribute__((weak)) int runtime_mods_enabled(int index);
__attribute__((weak)) int runtime_mods_usable(int index);
__attribute__((weak)) const char* runtime_mods_root(void);
__attribute__((weak)) const char* runtime_mods_name(int index);
__attribute__((weak)) const char* runtime_mods_content_root(int index);
}

namespace BbModLua {
namespace {

using u8 = std::uint8_t;
using u64 = std::uint64_t;

constexpr int MaxSites = 2048;
constexpr int MaxMods = 64;
constexpr int MaxErrors = 8;
constexpr std::size_t MaxScriptBytes = 4u << 20;

struct Mod;

struct Slot {
    std::atomic<Mod*> mod{nullptr};
    std::atomic<int> ref{LUA_NOREF};
};

struct Site {
    std::atomic<u64> address{0};
    std::atomic<u64> bound{0}; // bit i: slots[i] has a function
    std::array<Slot, MaxMods> slots{};
};

Site sites[MaxSites];
std::mutex sites_mutex;
int site_count = 0;
std::unordered_map<u64, int> address_sites;
std::unordered_map<std::string, int> signature_sites;

struct Watched {
    std::string path;
    long long mtime_ns = 0;
    long long size = 0;
};

struct Pending {
    int site = 0;
    int ref = LUA_NOREF;
};

struct Mod {
    int slot = 0;
    std::string key;
    std::string name;
    std::string scripts_dir;  // <mod>/scripts, listed for *.lua
    std::string test_source;  // LoadScriptForTest: the one file to watch
    std::vector<Watched> files;
    u64 fingerprint = 0;
    bool loaded_once = false;

    lua_State* state = nullptr;
    int args_ref = LUA_NOREF;
    std::vector<Pending> pending;
    std::vector<int> bound_sites;
    bool disabled = false;
    bool watching = false;
    int errors = 0;
    std::atomic<long long> next_reload{0};
    std::mutex mutex;
};

std::vector<std::unique_ptr<Mod>> mods;
std::mutex mods_mutex;
std::atomic<int> reload_ns{1'000'000'000};
std::FILE* journal = nullptr;
std::mutex journal_mutex;
LogSink log_sink = nullptr;
void* log_context = nullptr;
u8* image_base = nullptr;
u64 image_size = 0;
thread_local Mod* loading_mod = nullptr;

long long NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

long long FileTimeNs(const struct stat& st) {
#if defined(__APPLE__)
    return st.st_mtimespec.tv_sec * 1'000'000'000ll + st.st_mtimespec.tv_nsec;
#elif defined(_WIN32)
    return st.st_mtime * 1'000'000'000ll;
#else
    return st.st_mtim.tv_sec * 1'000'000'000ll + st.st_mtim.tv_nsec;
#endif
}

void Journal(const char* mod, const char* text) {
    if (log_sink) log_sink(log_context, mod, text);
    {
        std::scoped_lock lock{journal_mutex};
        std::printf("Mods: lua: [%s] %s\n", mod, text);
        std::fflush(stdout);
        if (journal) {
            std::fprintf(journal, "[%s] %s\n", mod, text);
            std::fflush(journal);
        }
    }
}

void LogF(const char* mod, const char* format, ...) __attribute__((format(printf, 2, 3)));
void LogF(const char* mod, const char* format, ...) {
    char text[2048];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    Journal(mod, text);
}

/// A whole-instruction prefix of the hooked function that can be moved into the trampoline: at
/// least five bytes, no rip-relative operand and no relative branch. A relative instruction after
/// the fifth byte ends the prefix (the hook returns there).
bool ExpectedPrologue(const u8* code, std::size_t available, std::vector<u8>& out,
                      std::string& error) {
    out.clear();
    std::size_t offset = 0;
    while (offset < available && offset < 64) {
        ZydisDecodedInstruction instruction{};
        std::array<ZydisDecodedOperand, ZYDIS_MAX_OPERAND_COUNT> operands{};
        const auto status = Common::Decoder::Instance()->decodeInstruction(
            instruction, operands.data(), const_cast<u8*>(code) + offset, available - offset);
        if (!ZYAN_SUCCESS(status) || instruction.length == 0 ||
            instruction.length > available - offset) {
            error = "cannot decode the function's first instructions";
            return false;
        }
        bool relative = false;
        for (std::uint8_t i = 0; i < instruction.operand_count; ++i) {
            const ZydisDecodedOperand& operand = operands[i];
            if ((operand.type == ZYDIS_OPERAND_TYPE_IMMEDIATE && operand.imm.is_relative) ||
                (operand.type == ZYDIS_OPERAND_TYPE_MEMORY &&
                 (operand.mem.base == ZYDIS_REGISTER_RIP ||
                  operand.mem.base == ZYDIS_REGISTER_EIP))) {
                relative = true;
            }
        }
        if (relative) {
            if (offset >= 5) break;
            error = "the first five bytes use relative addressing; choose another signature "
                    "(one whose function starts with a plain prologue)";
            return false;
        }
        offset += instruction.length;
        if (offset >= 5) break;
    }
    if (offset < 5) {
        error = "the function's first instructions are shorter than five bytes";
        return false;
    }
    out.assign(code, code + offset);
    return true;
}

/// Whether [offset, offset + 8) lies in a PT_LOAD segment with PF_X. The probe's image starts
/// with the ELF header; a signature that matches data is refused instead of patched.
bool ExecutableAt(std::size_t offset) {
    if (!image_base || image_size < 64 || offset >= image_size) return false;
    if (std::memcmp(image_base, "\177ELF\2\1\1", 7) != 0) return true; // not an ELF: tests
    u64 phoff = 0;
    std::uint16_t phentsize = 0, phnum = 0;
    std::memcpy(&phoff, image_base + 32, 8);
    std::memcpy(&phentsize, image_base + 54, 2);
    std::memcpy(&phnum, image_base + 56, 2);
    if (phentsize < 56 || phoff > image_size || u64(phnum) * phentsize > image_size - phoff) {
        return false;
    }
    for (std::uint16_t i = 0; i < phnum; ++i) {
        const u8* ph = image_base + phoff + u64(i) * phentsize;
        std::uint32_t type = 0, flags = 0;
        u64 vaddr = 0, memsz = 0;
        std::memcpy(&type, ph, 4);
        std::memcpy(&flags, ph + 4, 4);
        std::memcpy(&vaddr, ph + 16, 8);
        std::memcpy(&memsz, ph + 40, 8);
        if (type == 1 && (flags & 1) && offset >= vaddr && offset < vaddr + memsz) return true;
    }
    return false;
}

/// Resolves a script's target: a name from the active game profile first, then a byte signature.
bool ResolveTarget(const char* target, std::string& signature, std::string& error) {
    if (const Game::Profile* profile = Game::Active()) {
        for (const Game::NamedCode& named : profile->mod_functions) {
            if (named.name && std::strcmp(named.name, target) == 0) {
                signature = named.signature ? named.signature : "";
                if (signature.empty()) {
                    error = "the game profile's name has no signature";
                    return false;
                }
                return true;
            }
        }
    }
    // profiles/<game>.toml's [logic]: a function by a name that survives the game's version.
    if (const Game::ProfileValue* named =
            Game::Lookup("logic." + std::string(target));
        named != nullptr && named->type == Game::ProfileValueType::String) {
        signature = named->text;
        return true;
    }
    bool signature_like = true;
    bool has_space = false;
    for (const char* p = target; *p; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c == ' ' || c == '\t') {
            has_space = true;
            continue;
        }
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                         (c >= 'A' && c <= 'F') || c == 'x' || c == 'X';
        if (!hex && c != '?' && c != '+') {
            signature_like = false;
            break;
        }
    }
    // A space makes a byte signature even when a byte is malformed ("55 GG"), so the journal
    // explains the bad signature instead of looking for a function of that name.
    if (has_space) signature_like = true;
    if (!signature_like) {
        error = "no function named '" + std::string(target) +
                "' in the game profile (use a byte signature instead)";
        return false;
    }
    BbModSig::Pattern pattern;
    std::string parse_error;
    if (!BbModSig::Parse(target, pattern, parse_error)) {
        error = "bad byte signature: " + parse_error;
        return false;
    }
    signature = target;
    return true;
}

void PS4_SYSV_ABI DispatchHook(u64 tag, const Core::GuestRegisterSnapshot* registers);

int BindSite(Mod* mod, const char* signature, std::string& error) {
    (void)mod;
    {
        std::scoped_lock lock{sites_mutex};
        if (const auto found = signature_sites.find(signature); found != signature_sites.end()) {
            return found->second;
        }
    }
    std::size_t offset = 0;
    if (!BbModSig::Find(signature, image_base, image_size, offset, error)) return -1;
    if (!ExecutableAt(offset)) {
        error = "the signature matched bytes outside the game's executable segments";
        return -1;
    }
    if (offset + 5 > image_size) {
        error = "the signature's function is shorter than five bytes";
        return -1;
    }
    const u64 address = reinterpret_cast<u64>(image_base) + offset;
    std::vector<u8> prologue;
    if (!ExpectedPrologue(image_base + offset, image_size - offset, prologue, error)) return -1;
    std::scoped_lock lock{sites_mutex};
    if (const auto found = signature_sites.find(signature); found != signature_sites.end()) {
        return found->second; // another script installed it meanwhile
    }
    if (const auto found = address_sites.find(address); found != address_sites.end()) {
        signature_sites.emplace(signature, found->second);
        return found->second;
    }
    if (site_count == MaxSites) {
        error = "too many hooks (the limit is 2048)";
        return -1;
    }
    const int index = site_count;
    Site& site = sites[index];
    if (!Core::InstallGuestCodeHook(image_base + offset, prologue, u64(index) + 1, DispatchHook)) {
        error = "the function's prologue cannot be hooked (see the guest code hook line above; "
                "another hook may overlap it)";
        return -1;
    }
    site.address.store(address, std::memory_order_release);
    address_sites.emplace(address, index);
    signature_sites.emplace(signature, index);
    ++site_count;
    return index;
}

// Lua callbacks -----------------------------------------------------------------------------------

int LuaLog(lua_State* L) {
    Mod* mod = static_cast<Mod*>(lua_touserdata(L, lua_upvalueindex(1)));
    const int count = lua_gettop(L);
    std::string text;
    for (int i = 1; i <= count; ++i) {
        std::size_t length = 0;
        const char* value = luaL_tolstring(L, i, &length);
        if (i > 1) text.push_back(' ');
        if (value) text.append(value, length);
        lua_pop(L, 1);
    }
    Journal(mod ? mod->name.c_str() : "?", text.c_str());
    return 0;
}

int LuaReadU32(lua_State* L) {
    const lua_Integer address = luaL_checkinteger(L, 1);
    const u64 at = static_cast<u64>(address);
    if (!runtime_memory_is_mapped(at, sizeof(std::uint32_t))) {
        char text[96];
        std::snprintf(text, sizeof(text), "read_u32: the game address 0x%llx is not mapped",
                      static_cast<unsigned long long>(at));
        return luaL_error(L, "%s", text);
    }
    std::uint32_t value = 0;
    runtime_memory_read_backing(at, &value, sizeof(value));
    lua_pushinteger(L, static_cast<lua_Integer>(value));
    return 1;
}

int LuaReadF32(lua_State* L) {
    const lua_Integer address = luaL_checkinteger(L, 1);
    const u64 at = static_cast<u64>(address);
    if (!runtime_memory_is_mapped(at, sizeof(std::uint32_t))) {
        char text[96];
        std::snprintf(text, sizeof(text), "read_f32: the game address 0x%llx is not mapped",
                      static_cast<unsigned long long>(at));
        return luaL_error(L, "%s", text);
    }
    std::uint32_t bits = 0;
    float value = 0.0f;
    runtime_memory_read_backing(at, &bits, sizeof(bits));
    std::memcpy(&value, &bits, sizeof(value));
    lua_pushnumber(L, static_cast<lua_Number>(value));
    return 1;
}

int LuaNowMs(lua_State* L) {
    lua_pushinteger(L, static_cast<lua_Integer>(NowNs() / 1'000'000));
    return 1;
}

/// bine.set_inject_param(index, x, y, z, w): the live override of one injected shader's
/// `mod_params[index]` (docs/mods/lua.md). Push constants only: no pipeline is rebuilt.
int LuaSetInjectParam(lua_State* L) {
    const lua_Integer index = luaL_checkinteger(L, 1);
    if (index < 0 || index >= 4) {
        return luaL_error(L, "set_inject_param: index must be 0..3");
    }
    const float x = static_cast<float>(luaL_checknumber(L, 2));
    const float y = static_cast<float>(luaL_checknumber(L, 3));
    const float z = static_cast<float>(luaL_checknumber(L, 4));
    const float w = static_cast<float>(luaL_checknumber(L, 5));
    GcnV2::Inject::SetLiveParam(static_cast<u32>(index), {x, y, z, w});
    return 0;
}

/// bine.clear_inject_params(): the manifest's `[shader_inject] params` again.
int LuaClearInjectParams(lua_State* L) {
    GcnV2::Inject::ClearLiveParams();
    return 0;
}

/// bine.camera_position()/bine.camera_forward(): the last committed scene camera in the world,
/// or nil before the first one. The values are the render camera, not the player character.
int LuaCameraPosition(lua_State* L) {
    float position[3], forward[3];
    if (!Vulkan::V2Camera::WorldCamera(position, forward)) {
        lua_pushnil(L);
        return 1;
    }
    for (const float value : position) {
        lua_pushnumber(L, static_cast<lua_Number>(value));
    }
    return 3;
}

int LuaCameraForward(lua_State* L) {
    float position[3], forward[3];
    if (!Vulkan::V2Camera::WorldCamera(position, forward)) {
        lua_pushnil(L);
        return 1;
    }
    for (const float value : forward) {
        lua_pushnumber(L, static_cast<lua_Number>(value));
    }
    return 3;
}

/// require_api(N): the script needs at least API N.  A newer build accepts an older script, never
/// the other way around; the error is the load error of the script (docs/MODDING.md).
int LuaRequireApi(lua_State* L) {
    const lua_Integer wanted = luaL_checkinteger(L, 1);
    if (wanted < BINE_MOD_API_MIN || wanted > BINE_MOD_API_VERSION) {
        return luaL_error(L, "this mod needs mods API %d, this build supports %d..%d (update bine)",
                          static_cast<int>(wanted), BINE_MOD_API_MIN, BINE_MOD_API_VERSION);
    }
    return 0;
}

int LuaHook(lua_State* L) {
    Mod* mod = loading_mod;
    if (!mod) {
        return luaL_error(L, "hook() may only be called while the script is loading");
    }
    const char* target = luaL_checkstring(L, 1);
    luaL_checktype(L, 2, LUA_TFUNCTION);
    std::string signature, error;
    if (!ResolveTarget(target, signature, error)) return luaL_error(L, "%s", error.c_str());
    const int site = BindSite(mod, signature.c_str(), error);
    if (site < 0) {
        return luaL_error(L, "hook('%s'): %s", target, error.c_str());
    }
    for (const Pending& pending : mod->pending) {
        if (pending.site == site) {
            return luaL_error(L, "hook('%s'): the same function is already hooked by this script",
                              target);
        }
    }
    lua_pushvalue(L, 2);
    const int ref = luaL_ref(L, LUA_REGISTRYINDEX);
    mod->pending.push_back({site, ref});
    return 0;
}

// State and scripts -------------------------------------------------------------------------------

bool EmptyProfileValue(const Game::ProfileValue& value) {
    switch (value.type) {
    case Game::ProfileValueType::String:
        return value.text.empty();
    case Game::ProfileValueType::Array:
        return value.array.empty();
    case Game::ProfileValueType::Table:
        return value.table.empty();
    case Game::ProfileValueType::None:
        return true;
    default:
        return false;
    }
}

void PushProfileValue(lua_State* L, const Game::ProfileValue& value) {
    switch (value.type) {
    case Game::ProfileValueType::String:
        lua_pushlstring(L, value.text.data(), value.text.size());
        break;
    case Game::ProfileValueType::Integer:
        lua_pushinteger(L, static_cast<lua_Integer>(value.integer));
        break;
    case Game::ProfileValueType::Float:
        lua_pushnumber(L, static_cast<lua_Number>(value.number));
        break;
    case Game::ProfileValueType::Boolean:
        lua_pushboolean(L, value.boolean ? 1 : 0);
        break;
    case Game::ProfileValueType::Array:
        lua_createtable(L, static_cast<int>(value.array.size()), 0);
        for (std::size_t i = 0; i < value.array.size(); ++i) {
            PushProfileValue(L, value.array[i]);
            lua_rawseti(L, -2, static_cast<lua_Integer>(i + 1));
        }
        break;
    case Game::ProfileValueType::Table:
        lua_createtable(L, 0, static_cast<int>(value.table.size()));
        for (const auto& field : value.table) {
            // An empty value is "not found yet": a section reads as if the key were absent.
            if (EmptyProfileValue(field.second)) {
                continue;
            }
            PushProfileValue(L, field.second);
            lua_setfield(L, -2, field.first.c_str());
        }
        break;
    case Game::ProfileValueType::None:
        lua_pushnil(L);
        break;
    }
}

/// profile.get("render.player_vs") -> the value, or nil when the profile does not know it.
int LuaProfileGet(lua_State* L) {
    const char* key = luaL_checkstring(L, 1);
    const Game::ProfileValue* value = Game::Lookup(key);
    if (value == nullptr) {
        lua_pushnil(L);
        return 1;
    }
    PushProfileValue(L, *value);
    return 1;
}

lua_State* NewState(Mod* mod, int& args_ref) {
    lua_State* L = luaL_newstate();
    if (!L) return nullptr;
    luaL_requiref(L, "_G", luaopen_base, 1);
    lua_pop(L, 1);
    luaL_requiref(L, LUA_TABLIBNAME, luaopen_table, 1);
    lua_pop(L, 1);
    luaL_requiref(L, LUA_STRLIBNAME, luaopen_string, 1);
    lua_pop(L, 1);
    luaL_requiref(L, LUA_MATHLIBNAME, luaopen_math, 1);
    lua_pop(L, 1);
    luaL_requiref(L, LUA_UTF8LIBNAME, luaopen_utf8, 1);
    lua_pop(L, 1);
    // No io/os/package/debug: a mod sees the game's memory through read_u32/read_f32 only.
    for (const char* name : {"dofile", "loadfile", "require", "collectgarbage"}) {
        lua_pushnil(L);
        lua_setglobal(L, name);
    }
    lua_pushlightuserdata(L, mod);
    lua_setfield(L, LUA_REGISTRYINDEX, "bbmod");
    lua_pushlightuserdata(L, mod);
    lua_pushcclosure(L, LuaLog, 1);
    lua_setglobal(L, "log");
    lua_getglobal(L, "log");
    lua_setglobal(L, "print");
    lua_register(L, "hook", LuaHook);
    lua_register(L, "read_u32", LuaReadU32);
    lua_register(L, "read_f32", LuaReadF32);
    lua_register(L, "now_ms", LuaNowMs);
    lua_register(L, "require_api", LuaRequireApi);
    // bine.api_version and the live shader/camera calls (docs/mods/lua.md).
    lua_createtable(L, 0, 5);
    lua_pushinteger(L, BINE_MOD_API_VERSION);
    lua_setfield(L, -2, "api_version");
    lua_pushcfunction(L, LuaSetInjectParam);
    lua_setfield(L, -2, "set_inject_param");
    lua_pushcfunction(L, LuaClearInjectParams);
    lua_setfield(L, -2, "clear_inject_params");
    lua_pushcfunction(L, LuaCameraPosition);
    lua_setfield(L, -2, "camera_position");
    lua_pushcfunction(L, LuaCameraForward);
    lua_setfield(L, -2, "camera_forward");
    lua_setglobal(L, "bine");
    // The game's knowledge profile (profiles/<game>.toml): what a name means in this game.
    lua_createtable(L, 0, 1);
    lua_pushcfunction(L, LuaProfileGet);
    lua_setfield(L, -2, "get");
    lua_setglobal(L, "profile");
    // The arguments table is made once and rewritten per call (no table per hook call).
    lua_createtable(L, 6, 0);
    for (int i = 1; i <= 6; ++i) {
        lua_pushinteger(L, 0);
        lua_rawseti(L, -2, i);
    }
    args_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    lua_checkstack(L, 16);
    return L;
}

void ClearBindings(Mod* mod) {
    for (const int site : mod->bound_sites) {
        Site& at = sites[site];
        at.slots[mod->slot].ref.store(LUA_NOREF, std::memory_order_release);
        at.bound.fetch_and(~(u64(1) << mod->slot), std::memory_order_release);
    }
    mod->bound_sites.clear();
}

void BindPending(Mod* mod) {
    ClearBindings(mod);
    for (const Pending& pending : mod->pending) {
        Site& site = sites[pending.site];
        site.slots[mod->slot].mod.store(mod, std::memory_order_release);
        site.slots[mod->slot].ref.store(pending.ref, std::memory_order_release);
        site.bound.fetch_or(u64(1) << mod->slot, std::memory_order_release);
        mod->bound_sites.push_back(pending.site);
    }
    mod->pending.clear();
}

/// Runs one source in a state that is already open. Errors leave the state on the stack.
bool RunChunk(lua_State* L, const char* name, const char* text, std::size_t length,
              std::string& error) {
    const int status = luaL_loadbufferx(L, text, length, name, "t");
    if (status != LUA_OK) {
        const char* message = lua_tostring(L, -1);
        error = std::string(name) + ": " + (message ? message : "cannot load the script");
        lua_pop(L, 1);
        return false;
    }
    if (lua_pcall(L, 0, 0, 0) != LUA_OK) {
        const char* message = lua_tostring(L, -1);
        error = std::string(name) + ": " + (message ? message : "script error");
        lua_pop(L, 1);
        return false;
    }
    return true;
}

struct Source {
    std::string name;
    std::string text;
};

bool ReadFile(const std::string& path, std::string& text, long long& mtime_ns, long long& size,
              std::string& error) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) {
        error = "cannot stat " + path;
        return false;
    }
    if (st.st_size < 0 || u64(st.st_size) > MaxScriptBytes) {
        error = path + ": script is larger than 4 MiB";
        return false;
    }
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) {
        error = "cannot open " + path;
        return false;
    }
    text.resize(std::size_t(st.st_size));
    const std::size_t read = text.empty() ? 0 : std::fread(text.data(), 1, text.size(), file);
    std::fclose(file);
    if (read != text.size()) {
        error = "cannot read " + path;
        return false;
    }
    mtime_ns = FileTimeNs(st);
    size = st.st_size;
    return true;
}

u64 Mix(u64 hash, u64 value) {
    hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
    return hash;
}

/// The scripts of a mod in load order and a fingerprint of their names, times and sizes. A reload
/// check therefore only stats the files; their text is read when the fingerprint changes.
bool ReadSources(Mod* mod, std::vector<Source>& sources, u64& fingerprint, std::string& error) {
    sources.clear();
    fingerprint = 0;
    std::vector<Watched> files;
    if (!mod->test_source.empty()) {
        files.push_back({mod->test_source, 0, 0});
    } else if (!mod->scripts_dir.empty()) {
        DIR* dir = opendir(mod->scripts_dir.c_str());
        if (dir) {
            std::vector<std::string> names;
            for (struct dirent* entry; (entry = readdir(dir));) {
                const std::string name = entry->d_name;
                if (name.size() > 4 && name.compare(name.size() - 4, 4, ".lua") == 0) {
                    names.push_back(name);
                }
            }
            closedir(dir);
            std::sort(names.begin(), names.end());
            for (const std::string& name : names) {
                files.push_back({mod->scripts_dir + "/" + name, 0, 0});
            }
        }
    }
    for (Watched& file : files) {
        struct stat st {};
        if (stat(file.path.c_str(), &st) != 0) {
            error = "cannot stat " + file.path;
            return false;
        }
        if (st.st_size < 0 || u64(st.st_size) > MaxScriptBytes) {
            error = file.path + ": script is larger than 4 MiB";
            return false;
        }
        file.mtime_ns = FileTimeNs(st);
        file.size = st.st_size;
        fingerprint = Mix(fingerprint, std::hash<std::string>{}(file.path));
        fingerprint = Mix(fingerprint, u64(file.mtime_ns));
        fingerprint = Mix(fingerprint, u64(file.size));
    }
    mod->files = files;
    if (fingerprint == mod->fingerprint) return true;
    for (const Watched& file : files) {
        Source source;
        long long mtime_ns = 0, size = 0;
        if (!ReadFile(file.path, source.text, mtime_ns, size, error)) return false;
        source.name = "@" + file.path;
        sources.push_back(std::move(source));
    }
    return true;
}

bool LoadLocked(Mod* mod, const std::vector<Source>& sources, u64 fingerprint,
                std::string& error) {
    int args_ref = LUA_NOREF;
    lua_State* L = NewState(mod, args_ref);
    if (!L) {
        error = "cannot create a Lua state (out of memory)";
        return false;
    }
    mod->pending.clear();
    loading_mod = mod;
    bool ok = true;
    for (const Source& source : sources) {
        if (!RunChunk(L, source.name.c_str(), source.text.data(), source.text.size(), error)) {
            ok = false;
            break;
        }
    }
    loading_mod = nullptr;
    if (!ok) {
        lua_close(L);
        mod->pending.clear();
        return false;
    }
    BindPending(mod);
    if (mod->state) lua_close(mod->state);
    mod->state = L;
    mod->args_ref = args_ref;
    mod->fingerprint = fingerprint;
    mod->loaded_once = true;
    mod->errors = 0;
    mod->disabled = false;
    LogF(mod->name.c_str(), "loaded %zu script(s), %zu hook(s)", sources.size(),
         mod->bound_sites.size());
    return true;
}

void ReloadLocked(Mod* mod) {
    std::vector<Source> sources;
    u64 fingerprint = 0;
    std::string error;
    if (!ReadSources(mod, sources, fingerprint, error)) {
        LogF(mod->name.c_str(), "reload: %s (the previous state stays)", error.c_str());
        mod->fingerprint = fingerprint;
        return;
    }
    if (fingerprint == mod->fingerprint) return;
    LogF(mod->name.c_str(), "reloading %zu script(s)", sources.size());
    if (LoadLocked(mod, sources, fingerprint, error)) {
        return;
    }
    mod->fingerprint = fingerprint;
    ++mod->errors;
    LogF(mod->name.c_str(), "reload failed: %s (the previous state stays)", error.c_str());
    if (mod->errors >= MaxErrors) {
        mod->disabled = true;
        LogF(mod->name.c_str(), "disabled after %d errors", mod->errors);
    }
}

/// The hook's entry. Called on the game's thread with the SysV ABI; it must not throw.
void PS4_SYSV_ABI DispatchHook(u64 tag, const Core::GuestRegisterSnapshot* registers) {
    if (tag == 0 || tag > u64(MaxSites)) return;
    try {
    Site& site = sites[tag - 1];
    u64 bound = site.bound.load(std::memory_order_acquire);
    while (bound) {
        const int slot = std::countr_zero(bound);
        bound &= bound - 1;
        Mod* mod = site.slots[slot].mod.load(std::memory_order_acquire);
        if (!mod) continue;
        if (mod->watching) {
            // The file check is rate-limited: a stat per second, not one per call.
            const long long now = NowNs();
            const long long interval = reload_ns.load(std::memory_order_relaxed);
            long long next = mod->next_reload.load(std::memory_order_relaxed);
            if (now >= next &&
                mod->next_reload.compare_exchange_strong(next, now + interval,
                                                        std::memory_order_relaxed)) {
                std::scoped_lock lock{mod->mutex};
                ReloadLocked(mod);
            }
        }
        std::scoped_lock lock{mod->mutex};
        if (!mod->state || mod->disabled) continue;
        const int ref = site.slots[slot].ref.load(std::memory_order_acquire);
        if (ref == LUA_NOREF) continue;
        lua_State* L = mod->state;
        constexpr int Args = 6;
        const u64 values[Args] = {registers->rdi, registers->rsi, registers->rdx,
                                  registers->rcx, registers->r8,  registers->r9};
        // lua_pcall wants the function below its arguments: function, then the one args table.
        lua_rawgeti(L, LUA_REGISTRYINDEX, ref);
        lua_rawgeti(L, LUA_REGISTRYINDEX, mod->args_ref);
        for (int i = 0; i < Args; ++i) {
            lua_pushinteger(L, static_cast<lua_Integer>(values[i]));
            lua_rawseti(L, -2, i + 1);
        }
        if (lua_pcall(L, 1, 0, 0) != LUA_OK) {
            const char* message = lua_tostring(L, -1);
            LogF(mod->name.c_str(), "script error %d/%d: %s", mod->errors + 1, MaxErrors,
                 message ? message : "unknown error");
            lua_pop(L, 1);
            if (++mod->errors >= MaxErrors) {
                mod->disabled = true;
                LogF(mod->name.c_str(), "disabled after %d errors", mod->errors);
            }
        }
    }
    } catch (...) {
        // A host allocation failed (or a mutex did): the hook must return to the game's code.
    }
}

Mod* FindOrCreateMod(const char* key, const char* name) {
    std::scoped_lock lock{mods_mutex};
    for (const auto& mod : mods) {
        if (mod->key == key) return mod.get();
    }
    if (int(mods.size()) >= MaxMods) return nullptr;
    auto mod = std::make_unique<Mod>();
    mod->slot = int(mods.size());
    mod->key = key ? key : "";
    mod->name = name ? name : key ? key : "";
    mods.push_back(std::move(mod));
    return mods.back().get();
}

void LoadMod(Mod* mod) {
    if (!mod) return;
    std::vector<Source> sources;
    u64 fingerprint = 0;
    std::string error;
    if (!ReadSources(mod, sources, fingerprint, error)) {
        LogF(mod->name.c_str(), "not loaded: %s", error.c_str());
        mod->fingerprint = fingerprint;
        ++mod->errors;
        return;
    }
    std::scoped_lock lock{mod->mutex};
    if (LoadLocked(mod, sources, fingerprint, error)) return;
    mod->fingerprint = fingerprint;
    ++mod->errors;
    LogF(mod->name.c_str(), "not loaded: %s", error.c_str());
}

void OpenJournal() {
    if (!runtime_mods_root) return;
    const char* root = runtime_mods_root();
    if (!root || !*root) return;
    const std::string path = std::string(root) + "/lua.log";
    journal = std::fopen(path.c_str(), "w");
    if (journal) std::printf("Mods: lua: journal %s\n", path.c_str());
}

} // namespace

void PatchImage(unsigned char* image, std::uint64_t size) {
    image_base = image;
    image_size = size;
    if (bb_env_off("BB_MOD_LUA")) {
        std::printf("Mods: lua: off (BB_MOD_LUA=0)\n");
        return;
    }
    OpenJournal();
    if (!runtime_mods_count || !runtime_mods_enabled || !runtime_mods_content_root) {
        std::printf("Mods: lua: no mods layer in this build\n");
        return;
    }
    reload_ns.store(std::max(0ll, bb_env_int("BB_MOD_LUA_RELOAD_MS", 1000)) * 1'000'000ll,
                    std::memory_order_relaxed);
    int scripts = 0;
    const int count = runtime_mods_count();
    int slot = 0;
    for (int i = 0; i < count; ++i) {
        if (runtime_mods_usable ? !runtime_mods_usable(i) : !runtime_mods_enabled(i)) continue;
        const char* root = runtime_mods_content_root(i);
        const char* name = runtime_mods_name ? runtime_mods_name(i) : "";
        if (!root || !*root) continue;
        if (slot >= MaxMods) {
            LogF(name, "not loaded: more than %d Lua mods", MaxMods);
            continue;
        }
        Mod* mod = FindOrCreateMod(root, name);
        if (!mod) continue;
        mod->scripts_dir = std::string(root) + "/scripts";
        mod->watching = true;
        DIR* dir = opendir(mod->scripts_dir.c_str());
        int files = 0;
        if (dir) {
            for (struct dirent* entry; (entry = readdir(dir));) {
                const std::string file = entry->d_name;
                if (file.size() > 4 && file.compare(file.size() - 4, 4, ".lua") == 0) ++files;
            }
            closedir(dir);
        }
        if (!files) continue;
        ++slot;
        scripts += files;
        LoadMod(mod);
    }
    if (!scripts) {
        std::printf("Mods: lua: no scripts in the applied mods\n");
    } else {
        std::printf("Mods: lua: %d script(s) in %d mod(s)\n", scripts, slot);
    }
    std::fflush(stdout);
    if (journal) {
        std::fflush(journal);
    }
}

bool CompileScriptForTest(const char* name, const char* text, std::size_t length,
                          std::string& error) {
    if (!text) {
        error = "no script text";
        return false;
    }
    lua_State* L = luaL_newstate();
    if (!L) {
        error = "cannot create a Lua state (out of memory)";
        return false;
    }
    const int status = luaL_loadbufferx(L, text, length, name ? name : "@test.lua", "t");
    if (status != LUA_OK) {
        const char* message = lua_tostring(L, -1);
        error = std::string(name ? name : "script") + ": " +
                (message ? message : "cannot load the script");
    }
    lua_close(L);
    return status == LUA_OK;
}

bool LoadScriptForTest(const char* mod_name, const char* source_path, const char* text,
                       unsigned char* image, std::uint64_t size) {
    image_base = image;
    image_size = size;
    Mod* mod = FindOrCreateMod(mod_name, mod_name);
    if (!mod || !text) return false;
    mod->test_source = source_path ? source_path : "";
    mod->scripts_dir.clear();
    mod->watching = !mod->test_source.empty();
    std::vector<Source> sources;
    sources.push_back({source_path ? "@" + std::string(source_path) : "@test.lua", text});
    u64 fingerprint = Mix(0, std::hash<std::string>{}(text));
    std::scoped_lock lock{mod->mutex};
    std::string error;
    if (!LoadLocked(mod, sources, fingerprint, error)) {
        LogF(mod->name.c_str(), "test load failed: %s", error.c_str());
        return false;
    }
    if (!mod->test_source.empty()) {
        std::vector<Source> disk;
        u64 disk_fingerprint = 0;
        std::string ignored;
        if (ReadSources(mod, disk, disk_fingerprint, ignored)) {
            mod->fingerprint = disk_fingerprint;
        } else {
            mod->watching = false;
        }
    }
    return true;
}

void SetLogSinkForTest(LogSink sink, void* context) {
    log_sink = sink;
    log_context = context;
}

void SetReloadCheckForTest(std::int64_t nanoseconds) {
    reload_ns.store(nanoseconds > 0 ? nanoseconds : 0, std::memory_order_relaxed);
}

void ShutdownForTest() {
    for (const auto& mod : mods) {
        std::scoped_lock lock{mod->mutex};
        ClearBindings(mod.get());
        if (mod->state) lua_close(mod->state);
        mod->state = nullptr;
    }
    {
        std::scoped_lock lock{sites_mutex};
        for (int i = 0; i < site_count; ++i) {
            sites[i].bound.store(0, std::memory_order_release);
            for (Slot& slot : sites[i].slots) {
                slot.mod.store(nullptr, std::memory_order_release);
                slot.ref.store(LUA_NOREF, std::memory_order_release);
            }
        }
        address_sites.clear();
        site_count = 0;
    }
    {
        std::scoped_lock lock{mods_mutex};
        mods.clear();
    }
    if (journal) {
        std::fclose(journal);
        journal = nullptr;
    }
    image_base = nullptr;
    image_size = 0;
}

} // namespace BbModLua
