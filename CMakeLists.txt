# SPDX-FileCopyrightText: Copyright 2026 bine contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# Standalone root build for bine-ps4 (`libbine_ps4.so` / `bine_ps4.dll`).
# Compiles strictly against `bine-sdk` (`-DBINE_SDK_DIR=...` or `find_package(BineSdk)`)
# with zero internal `bine` headers and zero `-Wl,--allow-shlib-undefined`.
cmake_minimum_required(VERSION 3.22)
project(bine-ps4 LANGUAGES C CXX)

# Some targets turn off GCC-only warnings (-Wno-class-memaccess); clang does not know them.
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wno-unknown-warning-option)
endif()
enable_testing()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BB_LTO "Link-time optimization of the GPU library" ON)
option(BB_NO_SEMANTIC_INTERPOSITION "Disable ELF semantic interposition on libbbgpu.so for LTO inlining and direct calls" ON)
set(BB_PGO "off" CACHE STRING "GCC profile-guided optimization: off, gen, use")
set_property(CACHE BB_PGO PROPERTY STRINGS off gen use)
set(BB_PGO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/pgo-data" CACHE PATH "GCC profile directory")
if (BB_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT bb_ipo_ok OUTPUT bb_ipo_error)
    if (bb_ipo_ok)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    else()
        message(WARNING "LTO unavailable: ${bb_ipo_error}")
    endif()
endif()

set(BINE_SDK_DIR "" CACHE PATH "Path to bine-sdk checkout or install prefix")
set(BINE_SDK_INCLUDE_DIR "")
if (BINE_SDK_DIR)
    if (EXISTS "${BINE_SDK_DIR}/include/bine/frontend.h")
        set(BINE_SDK_INCLUDE_DIR "${BINE_SDK_DIR}/include")
    elseif (EXISTS "${BINE_SDK_DIR}/lib/cmake/BineSdk/BineSdkConfig.cmake")
        list(PREPEND CMAKE_PREFIX_PATH "${BINE_SDK_DIR}")
    endif()
endif()
if (NOT BINE_SDK_INCLUDE_DIR)
    find_package(BineSdk CONFIG QUIET)
    if (TARGET bine::sdk)
        get_target_property(BINE_SDK_INCLUDE_DIR bine::sdk INTERFACE_INCLUDE_DIRECTORIES)
    elseif (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/bine/gpu_vulkan_abi.h")
        set(BINE_SDK_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include")
    endif()
endif()
if (NOT BINE_SDK_INCLUDE_DIR)
    message(FATAL_ERROR "bine-sdk not found. Pass -DBINE_SDK_DIR=/path/to/bine-sdk.")
endif()
message(STATUS "bine-ps4 using bine-sdk headers: ${BINE_SDK_INCLUDE_DIR}")

# CPU-only regression checks for the PS4-side helpers that used to live in the core. They need
# no GPU, game or runtime; the implementation under test is in this tree.
add_executable(trophy-test tests/test_trophies.cpp gpu/shim/bbport_trophy_data.cpp)
target_compile_options(trophy-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(trophy-test PRIVATE gpu/shim)
add_test(NAME trophy-test COMMAND trophy-test)

add_executable(motion-history-test tests/test_motion_history.cpp)
target_compile_options(motion-history-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(motion-history-test PRIVATE .)
add_test(NAME motion-history-test COMMAND motion-history-test)

add_executable(camera-matrices-test tests/test_camera_matrices.cpp)
target_compile_options(camera-matrices-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(camera-matrices-test PRIVATE .)
add_test(NAME camera-matrices-test COMMAND camera-matrices-test)

add_executable(zero-cp-records-test
    tests/test_zero_cp_records.cpp
    gpu/cp/zero_cp_records.cpp)
target_compile_options(zero-cp-records-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(zero-cp-records-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR} gpu gpu/platforms/ps4 gpu/third_party/half/include)
add_test(NAME zero-cp-records-test COMMAND zero-cp-records-test)

add_executable(zero-cp-assembler-test
    tests/test_zero_cp_assembler.cpp
    gpu/cp/zero_cp_assembler.cpp
    gpu/cp/zero_cp_records.cpp)
target_compile_options(zero-cp-assembler-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(zero-cp-assembler-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR} gpu gpu/platforms/ps4 gpu/third_party/half/include)
add_test(NAME zero-cp-assembler-test COMMAND zero-cp-assembler-test)

add_executable(test_cpu_slimming_phase1 tests/test_cpu_slimming_phase1.cpp)
target_compile_options(test_cpu_slimming_phase1 PRIVATE -UNDEBUG -Wall -Wextra -Werror)
add_test(NAME test_cpu_slimming_phase1 COMMAND test_cpu_slimming_phase1)

add_executable(test_cpu_slimming_phase2 tests/test_cpu_slimming_phase2.cpp)
target_compile_options(test_cpu_slimming_phase2 PRIVATE -UNDEBUG -Wall -Wextra -Werror)
add_test(NAME test_cpu_slimming_phase2 COMMAND test_cpu_slimming_phase2)

add_executable(test_cpu_slimming_phase3 tests/test_cpu_slimming_phase3.cpp)
target_compile_options(test_cpu_slimming_phase3 PRIVATE -UNDEBUG -Wall -Wextra -Werror)
add_test(NAME test_cpu_slimming_phase3 COMMAND test_cpu_slimming_phase3)

add_executable(inline-and-span-batch-test
    tests/test_inline_and_span_batch.cpp
    gpu/render/game_vk_pass_scale.cpp)
target_compile_options(inline-and-span-batch-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(inline-and-span-batch-test PRIVATE gpu)
add_test(NAME inline-and-span-batch-test COMMAND inline-and-span-batch-test)

find_package(Boost REQUIRED)
find_package(fmt REQUIRED)
find_package(magic_enum QUIET)
if (NOT magic_enum_FOUND)
    include(FetchContent)
    FetchContent_Declare(magic_enum GIT_REPOSITORY https://github.com/Neargye/magic_enum.git GIT_TAG v0.9.7)
    FetchContent_MakeAvailable(magic_enum)
endif()
find_package(tsl-robin-map QUIET)
if (NOT tsl-robin-map_FOUND)
    include(FetchContent)
    # Header-only: SOURCE_SUBDIR points at a directory without CMakeLists.txt so
    # MakeAvailable only downloads the sources (the upstream CMakeLists still asks for
    # CMake < 3.5, which CMake 4 rejects); declare the interface target ourselves.
    FetchContent_Declare(tsl-robin-map
        GIT_REPOSITORY https://github.com/Tessil/robin-map.git
        GIT_TAG v1.3.0
        SOURCE_SUBDIR include)
    FetchContent_MakeAvailable(tsl-robin-map)
    add_library(tsl_robin_map INTERFACE)
    target_include_directories(tsl_robin_map INTERFACE "${tsl-robin-map_SOURCE_DIR}/include")
    add_library(tsl::robin_map ALIAS tsl_robin_map)
endif()
find_package(miniz QUIET)
if (NOT miniz_FOUND)
    include(FetchContent)
    FetchContent_Declare(miniz GIT_REPOSITORY https://github.com/richgel999/miniz.git GIT_TAG 3.1.2)
    FetchContent_MakeAvailable(miniz)
    # libbine_ps4.so links this static library: it must be position independent (distro gcc does
    # not default to PIC for static libs; the Nix toolchain hid this).
    set_target_properties(miniz PROPERTIES POSITION_INDEPENDENT_CODE ON SYSTEM ON C_VISIBILITY_PRESET hidden)
    if (NOT TARGET miniz::miniz)
        add_library(miniz::miniz ALIAS miniz)
    endif()
endif()
find_package(Threads REQUIRED)

add_executable(test_cpu_slimming_carbon tests/test_cpu_slimming_carbon.cpp)
target_compile_options(test_cpu_slimming_carbon PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_link_libraries(test_cpu_slimming_carbon PRIVATE Threads::Threads)
add_test(NAME test_cpu_slimming_carbon COMMAND test_cpu_slimming_carbon)

find_package(Zydis REQUIRED)
find_path(XBYAK_INCLUDE_DIR xbyak/xbyak.h)
find_package(PkgConfig REQUIRED)
pkg_check_modules(XXHASH REQUIRED IMPORTED_TARGET libxxhash)
pkg_check_modules(SDL3 REQUIRED IMPORTED_TARGET sdl3)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswscale libswresample)
find_program(GLSLANG_COMPILER NAMES glslang glslangValidator REQUIRED)

option(BINE_PS4_BUILD_RUNTIME "Build PS4 C runtime (src/ + LibAtrac9) into bine_ps4" ON)
option(BINE_PS4_BUILD_FULL_ENGINE "Build full libbbgpu.so + bb-probe renderer against installed BineCore + BineSdk" ON)
set(BINE_CORE_DIR "" CACHE PATH "Path to installed BineCore prefix or CMake config directory")
if (BINE_CORE_DIR)
    list(PREPEND CMAKE_PREFIX_PATH "${BINE_CORE_DIR}")
endif()

set(_spirv_hints "")
if (DEFINED ENV{CMAKE_INCLUDE_PATH})
    string(REPLACE ":" ";" _spirv_hints "$ENV{CMAKE_INCLUDE_PATH}")
endif()
find_package(SPIRV-Headers CONFIG QUIET)
if (TARGET SPIRV-Headers::SPIRV-Headers)
    get_target_property(SPIRV_HEADERS_INCLUDE_DIR SPIRV-Headers::SPIRV-Headers INTERFACE_INCLUDE_DIRECTORIES)
else()
    find_path(SPIRV_HEADERS_INCLUDE_DIR spirv/unified1/spirv.hpp11
        HINTS ${_spirv_hints}
        REQUIRED)
endif()

set(PS4_GENERATED_INCLUDE ${CMAKE_CURRENT_BINARY_DIR}/generated/include)
set(PS4_GENERATED_SHADERS ${PS4_GENERATED_INCLUDE}/bbgpu/shaders)
set(PS4_HEADER_CMAKE ${CMAKE_CURRENT_BINARY_DIR}/ps4_shader_header.cmake)
file(WRITE "${PS4_HEADER_CMAKE}"
    "file(READ \"\${HEADER_FILE}\" _content)\n"
    "string(REPLACE \"#pragma once\" \"#pragma once\\n#include <cstdint>\" _content \"\${_content}\")\n"
    "file(WRITE \"\${HEADER_FILE}\" \"\${_content}\")\n")

function(add_ps4_shader SOURCE SHADER_NAME)
    set(OUT ${PS4_GENERATED_SHADERS}/${SHADER_NAME}.h)
    string(TOUPPER ${SHADER_NAME} SYMBOL)
    set(DEFINES ${ARGN})
    list(TRANSFORM DEFINES PREPEND "-D")
    add_custom_command(OUTPUT ${OUT}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${PS4_GENERATED_SHADERS}
        COMMAND ${GLSLANG_COMPILER} --target-env vulkan1.3 -o ${OUT} --vn ${SYMBOL} ${DEFINES}
                ${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE}
        COMMAND ${CMAKE_COMMAND} "-DHEADER_FILE=${OUT}" -P ${PS4_HEADER_CMAKE}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE} VERBATIM)
    list(APPEND PS4_GENERATED_HEADERS ${OUT})
    set(PS4_GENERATED_HEADERS ${PS4_GENERATED_HEADERS} PARENT_SCOPE)
endfunction()

set(PS4_GENERATED_HEADERS "")
add_ps4_shader(gpu/games/shaders/inf_particle_sort.comp inf_particle_sort_comp)
add_ps4_shader(gpu/games/shaders/inf_particle_sort.comp inf_particle_sort_verify_comp INF_SORT_VERIFY=1)
add_custom_target(ps4_shaders DEPENDS ${PS4_GENERATED_HEADERS})

file(GLOB_RECURSE PS4_PLATFORM_SOURCES CONFIGURE_DEPENDS gpu/platform/*.cpp)
if (NOT WIN32)
    list(FILTER PS4_PLATFORM_SOURCES EXCLUDE REGEX "/gpu/platform/win32/")
endif()
# macOS: the Linux interfaces under their Linux names (gpu/platform/macos), as win32/ does for
# Windows. Native arm64: the guest's code runs in bbcpu, which executes F16C and SSE4a itself, so
# the host-CPU emulators give way to arm64_emulation.cpp.
set(BINE_ARM64 OFF)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$" OR CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    set(BINE_ARM64 ON)
endif()
if (APPLE)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platform/macos/include/bine_macos.h>")
    include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platform/macos/include)
else()
    list(FILTER PS4_PLATFORM_SOURCES EXCLUDE REGEX "/gpu/platform/macos/")
endif()
if (BINE_ARM64)
    list(FILTER PS4_PLATFORM_SOURCES EXCLUDE REGEX "/gpu/platform/(f16c|sse4a)_emulation\\.cpp$")
else()
    list(FILTER PS4_PLATFORM_SOURCES EXCLUDE REGEX "/gpu/platform/macos/arm64_emulation\\.cpp$")
endif()
if (WIN32)
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-mno-ms-bitfields>)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platform/win32/include/bbport_win32.h>")
endif()
# Native arm64 (macOS): the host-side x86 intrinsics (cycle counts, spin waits, CRC32C) on arm64
# instructions; the guest's x86-64 code runs in bbcpu.
if (BINE_ARM64)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platform/macos/include/bine_arm64.h>")
    # The guest's x86-64 code runs in bbcpu (https://github.com/bloodborne-native/bbcpu): its
    # header for trap handlers and guest registers (gpu/common/guest_context.h).
    set(BBCPU_DIR "" CACHE PATH "bbcpu checkout (native arm64)")
    if (NOT EXISTS "${BBCPU_DIR}/src/cpu/bbcpu.h")
        message(FATAL_ERROR "Native arm64 needs bbcpu: pass -DBBCPU_DIR=/path/to/bbcpu (a checkout of https://github.com/bloodborne-native/bbcpu).")
    endif()
    include_directories(${BBCPU_DIR}/src/cpu)
    # bbcpu's build.sh makes out/libbbcpu.a (built against the same Zydis, Zydis::Zydis below).
    if (NOT EXISTS "${BBCPU_DIR}/out/libbbcpu.a")
        message(FATAL_ERROR "bbcpu is not built: run build.sh in ${BBCPU_DIR} (out/libbbcpu.a).")
    endif()
    set(BBCPU_LIBRARIES "${BBCPU_DIR}/out/libbbcpu.a")
endif()
# Zydis's package names its Zycore by bare name: on macOS the prefix it lives in is not on the
# linker's default path.
if (APPLE)
    find_library(BINE_ZYCORE Zycore REQUIRED)
    get_filename_component(BINE_ZYCORE_DIR "${BINE_ZYCORE}" DIRECTORY)
    link_directories(${BINE_ZYCORE_DIR})
endif()

file(GLOB_RECURSE PS4_SHADER_FRONTEND_SOURCES CONFIGURE_DEPENDS gpu/platforms/ps4/shader/*.cpp)
set(PS4_SHADER_RENDER_SOURCES
    gpu/platforms/ps4/render/gpl_spirv_indexed_cache.cpp
    gpu/platforms/ps4/render/gpl_state_cache.cpp
    gpu/platforms/ps4/render/shader_scan.cpp
    gpu/platforms/ps4/render/shader_scanner.cpp
    gpu/platforms/ps4/render/shader_psarc.cpp
    gpu/platforms/ps4/render/shader_ttdat.cpp
    gpu/platforms/ps4/render/shader_capture.cpp
    gpu/platforms/ps4/render/v2_frontend_cache.cpp
    gpu/platforms/ps4/render/v2_stage_synth.cpp
    gpu/platforms/ps4/render/game_vk_idle_flush.cpp
    gpu/platforms/ps4/render/ready_admission_shadow.cpp
    gpu/platforms/ps4/render/shader_recipe_pack.cpp
    gpu/platforms/ps4/render/v2_ready_hook_traps.cpp)
file(GLOB PS4_SHIM_SOURCES CONFIGURE_DEPENDS gpu/platforms/ps4/shim/*.cpp)
file(GLOB PS4_RESOURCES_SOURCES CONFIGURE_DEPENDS gpu/platforms/ps4/resources/*.cpp)
file(GLOB GNMLIB_SOURCES CONFIGURE_DEPENDS gpu/gnm_lib/*.cpp)
file(GLOB GAME_SOURCES CONFIGURE_DEPENDS gpu/games/*.cpp gpu/games/*/*.cpp)
file(GLOB CP_ONLY_SOURCES CONFIGURE_DEPENDS gpu/cp/*.cpp)
list(FILTER CP_ONLY_SOURCES EXCLUDE REGEX "/gpu/cp/cp_decoder\\.cpp$")
file(GLOB GCN_SOURCES CONFIGURE_DEPENDS gpu/gcn/*.cpp)

add_library(bine_ps4 SHARED
    ${PS4_PLATFORM_SOURCES}
    ${PS4_SHADER_FRONTEND_SOURCES}
    ${PS4_SHADER_RENDER_SOURCES}
    ${PS4_SHIM_SOURCES}
    ${PS4_RESOURCES_SOURCES}
    ${GNMLIB_SOURCES}
    ${GAME_SOURCES}
    ${CP_ONLY_SOURCES}
    ${GCN_SOURCES})
add_dependencies(bine_ps4 ps4_shaders)
set_target_properties(bine_ps4 PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    OUTPUT_NAME "bine_ps4")
target_include_directories(bine_ps4 PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    gpu
    ${PS4_GENERATED_INCLUDE}
    gpu/platforms/ps4
    gpu/platforms/ps4/shim
    gpu/platforms/ps4/resources
    gpu/platforms/ps4/render
    gpu/games
    gpu/cp
    gpu/third_party/gcn/include
    gpu/third_party/half/include
    ${SPIRV_HEADERS_INCLUDE_DIR})
if (XBYAK_INCLUDE_DIR)
    target_include_directories(bine_ps4 PRIVATE ${XBYAK_INCLUDE_DIR})
endif()
if (WIN32)
    target_include_directories(bine_ps4 PRIVATE gpu/platform/win32/include)
endif()
target_compile_definitions(bine_ps4 PRIVATE BINE_STANDALONE_PS4 BOOST_ASIO_STANDALONE NDEBUG)
target_compile_options(bine_ps4 PRIVATE -Wno-deprecated-declarations -Wno-missing-field-initializers)
if (APPLE)
    # Apple's linker has no version scripts: the exports of cmake/bine_ps4.map as an
    # exported-symbols list (C names with a leading underscore). It reports undefined symbols
    # by default (no --no-undefined) and binds a dylib's own calls directly.
    file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bine_ps4.map" bine_ps4_map_lines)
    set(bine_ps4_exports "")
    foreach(line IN LISTS bine_ps4_map_lines)
        if (line MATCHES "^[ \t]*([A-Za-z_][A-Za-z0-9_]*);")
            string(APPEND bine_ps4_exports "_${CMAKE_MATCH_1}\n")
        endif()
    endforeach()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bine_ps4.exports" "${bine_ps4_exports}")
    set_property(TARGET bine_ps4 APPEND PROPERTY
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bine_ps4.map")
    target_link_options(bine_ps4 PRIVATE
        "-Wl,-exported_symbols_list,${CMAKE_CURRENT_BINARY_DIR}/bine_ps4.exports")
elseif (NOT WIN32)
    set_property(TARGET bine_ps4 APPEND PROPERTY
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bine_ps4.map")
    target_link_options(bine_ps4 PRIVATE
        -Wl,--no-undefined
        -Wl,-Bsymbolic-functions
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/bine_ps4.map")
endif()
if (APPLE)
    # The full engine's symbols the frontend declares weak (runtime_gpu_host.h, probe.c,
    # kernel_api.c): resolved when the engine is loaded, as weak undefined symbols are on ELF.
    foreach(symbol BineGetGpuHostApi g_runtime_gpu_host_api bb_verify_contributors_table
                   bb_contributors_table_anchor bbgpu_gpu_touched bbgpu_straddle_report
                   bbgpu_window_loop)
        target_link_options(bine_ps4 PRIVATE "LINKER:-U,_${symbol}")
    endforeach()
endif()
if (BINE_ARM64)
    target_link_libraries(bine_ps4 PRIVATE ${BBCPU_LIBRARIES})
endif()
target_link_libraries(bine_ps4 PRIVATE Boost::headers magic_enum::magic_enum tsl::robin_map
    PkgConfig::XXHASH PkgConfig::SDL3 PkgConfig::FFMPEG miniz::miniz Zydis::Zydis fmt::fmt
    Threads::Threads ${CMAKE_DL_LIBS})

if (BINE_PS4_BUILD_RUNTIME)
    find_package(Vulkan REQUIRED)
    find_package(ZLIB REQUIRED)
    file(GLOB ATRAC9_SOURCES CONFIGURE_DEPENDS third_party/LibAtrac9/C/src/*.c)
    add_library(bine_ps4_atrac9 STATIC ${ATRAC9_SOURCES})
    set_target_properties(bine_ps4_atrac9 PROPERTIES
        C_VISIBILITY_PRESET hidden
        C_STANDARD 99
        C_EXTENSIONS ON
        POSITION_INDEPENDENT_CODE ON)
    target_compile_options(bine_ps4_atrac9 PRIVATE -w)

    file(GLOB PS4_RUNTIME_C_SOURCES CONFIGURE_DEPENDS src/runtime*.c)
    add_library(bine_ps4_runtime_core STATIC
        src/vulkan_smoke.c
        ${PS4_RUNTIME_C_SOURCES})
    if (APPLE)
        target_sources(bine_ps4_runtime_core PRIVATE gpu/platform/macos/posix_macos.c)
    endif()
    set_target_properties(bine_ps4_runtime_core PROPERTIES
        C_STANDARD 11
        C_EXTENSIONS ON
        POSITION_INDEPENDENT_CODE ON)
    target_include_directories(bine_ps4_runtime_core PRIVATE
        ${BINE_SDK_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
        src
        include
        third_party/LibAtrac9/C/src)
    target_compile_definitions(bine_ps4_runtime_core PRIVATE
        BINE_STANDALONE_PS4
        BINE_PS4_FRONTEND_LIB)
    target_compile_options(bine_ps4_runtime_core PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(bine_ps4_runtime_core PUBLIC
        bine_ps4_atrac9
        PkgConfig::SDL3
        Vulkan::Vulkan
        ZLIB::ZLIB
        Threads::Threads
        ${CMAKE_DL_LIBS}
        $<$<NOT:$<BOOL:${WIN32}>>:m>)

    add_library(bine_ps4_runtime STATIC src/probe.c)
    set_target_properties(bine_ps4_runtime PROPERTIES
        C_STANDARD 11
        C_EXTENSIONS ON
        POSITION_INDEPENDENT_CODE ON)
    target_include_directories(bine_ps4_runtime PRIVATE
        ${BINE_SDK_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
        src
        include
        third_party/LibAtrac9/C/src)
    target_compile_definitions(bine_ps4_runtime PRIVATE
        BINE_STANDALONE_PS4
        BINE_PS4_FRONTEND_LIB)
    target_compile_options(bine_ps4_runtime PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(bine_ps4_runtime PUBLIC bine_ps4_runtime_core)

    target_compile_definitions(bine_ps4 PRIVATE BINE_PS4_HAS_RUNTIME=1)
    target_include_directories(bine_ps4 PRIVATE src)
    target_link_libraries(bine_ps4 PRIVATE bine_ps4_runtime)
    if (APPLE)
        # Mach-O symbol names carry a leading underscore.
        target_link_options(bine_ps4 PRIVATE -Wl,-u,_bine_dev_register_export)
    elseif (NOT WIN32)
        target_link_options(bine_ps4 PRIVATE -Wl,-u,bine_dev_register_export)
    endif()
endif()

set(_bine_ps4_full_engine OFF)
if (BINE_PS4_BUILD_FULL_ENGINE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/rasterizer.cpp")
    find_package(BineCore CONFIG QUIET)
    if (TARGET bine::shader_core AND TARGET bine::core)
        set(_bine_ps4_full_engine ON)
    else()
        message(FATAL_ERROR "BineCore not found. Pass -DBINE_CORE_DIR=/path/to/bine-install or configure with -DBINE_PS4_BUILD_FULL_ENGINE=OFF to build libbine_ps4.so only.")
    endif()
endif()

if (_bine_ps4_full_engine)
    message(STATUS "bine-ps4: building full libbbgpu.so + bb-probe against BineCore + BineSdk")
    if (NOT BB_PGO STREQUAL "off")
        if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            message(FATAL_ERROR "BB_PGO requires GCC on Linux")
        endif()
        if (BB_PGO STREQUAL "gen" OR BB_PGO STREQUAL "generate")
            set(BB_PGO_FLAGS "-fprofile-generate=${BB_PGO_DIR}" -fprofile-update=atomic)
        elseif (BB_PGO STREQUAL "use")
            file(GLOB_RECURSE _bb_profiles "${BB_PGO_DIR}/*.gcda")
            if (NOT _bb_profiles)
                message(FATAL_ERROR "BB_PGO=use requires .gcda files in ${BB_PGO_DIR}")
            endif()
            set(BB_PGO_FLAGS "-fprofile-use=${BB_PGO_DIR}"
                -fprofile-partial-training -fprofile-correction)
        else()
            message(FATAL_ERROR "Unknown BB_PGO mode: ${BB_PGO}")
        endif()
        list(APPEND BB_PGO_FLAGS "-fprofile-prefix-path=${CMAKE_BINARY_DIR}")
    endif()
    find_package(Vulkan REQUIRED)
    find_package(VulkanMemoryAllocator CONFIG QUIET)
    if (NOT TARGET GPUOpen::VulkanMemoryAllocator)
        find_path(VMA_INCLUDE_DIR vk_mem_alloc.h PATH_SUFFIXES vma REQUIRED)
        add_library(GPUOpen::VulkanMemoryAllocator INTERFACE IMPORTED)
        target_include_directories(GPUOpen::VulkanMemoryAllocator INTERFACE ${VMA_INCLUDE_DIR})
    endif()
    if (NOT WIN32)
        pkg_check_modules(X11 REQUIRED IMPORTED_TARGET x11)
    endif()

    set(BB_GLSLANG_INCLUDE_HINTS "")
    if (DEFINED ENV{CMAKE_INCLUDE_PATH})
        string(REPLACE ":" ";" BB_GLSLANG_INCLUDE_HINTS "$ENV{CMAKE_INCLUDE_PATH}")
    endif()
    set(BB_GLSLANG_LIBRARY_HINTS "")
    if (DEFINED ENV{CMAKE_LIBRARY_PATH})
        string(REPLACE ":" ";" BB_GLSLANG_LIBRARY_HINTS "$ENV{CMAKE_LIBRARY_PATH}")
    endif()
    find_path(GLSLANG_INCLUDE_DIR glslang/Public/ShaderLang.h HINTS ${BB_GLSLANG_INCLUDE_HINTS})
    find_library(GLSLANG_LIBRARY NAMES glslang HINTS ${BB_GLSLANG_LIBRARY_HINTS})
    find_library(GLSLANG_SPIRV_LIBRARY NAMES SPIRV HINTS ${BB_GLSLANG_LIBRARY_HINTS})
    find_library(GLSLANG_LIMITS_LIBRARY NAMES glslang-default-resource-limits HINTS ${BB_GLSLANG_LIBRARY_HINTS})

    file(GLOB BB_LUA_SOURCES CONFIGURE_DEPENDS gpu/third_party/lua/*.c)
    list(REMOVE_ITEM BB_LUA_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/lua/lua.c
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/lua/luac.c)
    add_library(bbport_lua STATIC ${BB_LUA_SOURCES})
    target_include_directories(bbport_lua PUBLIC gpu/third_party/lua)
    target_compile_options(bbport_lua PRIVATE -w)
    set_target_properties(bbport_lua PROPERTIES POSITION_INDEPENDENT_CODE ON)

    set(FFX_VK_PORTABLE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(FFX_VK_PORTABLE_BUILD_PROBE OFF CACHE BOOL "" FORCE)
    set(_bbgpu_saved_c_vis "${CMAKE_C_VISIBILITY_PRESET}")
    set(_bbgpu_saved_cxx_vis "${CMAKE_CXX_VISIBILITY_PRESET}")
    set(_bbgpu_saved_inl_vis "${CMAKE_VISIBILITY_INLINES_HIDDEN}")
    set(CMAKE_C_VISIBILITY_PRESET hidden)
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
    add_subdirectory(gpu/third_party/fsr-vulkan EXCLUDE_FROM_ALL)
    if(_bbgpu_saved_c_vis)
        set(CMAKE_C_VISIBILITY_PRESET "${_bbgpu_saved_c_vis}")
    else()
        unset(CMAKE_C_VISIBILITY_PRESET)
    endif()
    if(_bbgpu_saved_cxx_vis)
        set(CMAKE_CXX_VISIBILITY_PRESET "${_bbgpu_saved_cxx_vis}")
    else()
        unset(CMAKE_CXX_VISIBILITY_PRESET)
    endif()
    if(_bbgpu_saved_inl_vis)
        set(CMAKE_VISIBILITY_INLINES_HIDDEN "${_bbgpu_saved_inl_vis}")
    else()
        unset(CMAKE_VISIBILITY_INLINES_HIDDEN)
    endif()

    set(BBGPU_SHADER_INCLUDE ${CMAKE_CURRENT_BINARY_DIR}/bbgpu_generated/include)
    set(BBGPU_OWN_SHADER_DIR ${BBGPU_SHADER_INCLUDE}/bbgpu/shaders)
    set(BBGPU_SHADER_HEADERS "")
    function(add_bbgpu_own_shader FILENAME SHADER_NAME)
        set(OUT ${BBGPU_OWN_SHADER_DIR}/${SHADER_NAME}.h)
        string(TOUPPER ${SHADER_NAME} SYMBOL)
        set(DEFINES ${ARGN})
        list(TRANSFORM DEFINES PREPEND "-D")
        add_custom_command(OUTPUT ${OUT}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${BBGPU_OWN_SHADER_DIR}
            COMMAND ${GLSLANG_COMPILER} --target-env vulkan1.3 -o ${OUT} --vn ${SYMBOL} ${DEFINES}
                    -I${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/amd-fsr1
                    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/${FILENAME}
            COMMAND ${CMAKE_COMMAND} "-DHEADER_FILE=${OUT}" -P ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/shaders/header.cmake
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gpu/${FILENAME} VERBATIM)
        list(APPEND BBGPU_SHADER_HEADERS ${OUT})
        set(BBGPU_SHADER_HEADERS ${BBGPU_SHADER_HEADERS} PARENT_SCOPE)
    endfunction()

    add_bbgpu_own_shader(render/shaders/depth_from_color.frag depth_from_color_frag)
    add_bbgpu_own_shader(render/shaders/texel_copy.frag texel_copy_frag)
    add_bbgpu_own_shader(render/shaders/pick_id.frag pick_id_frag)
    add_bbgpu_own_shader(render/shaders/texel_copy.frag texel_copy_msaa_frag MSAA_SOURCE=1)
    add_bbgpu_own_shader(buffers/shaders/fault_scan.comp fault_scan_comp)
    add_bbgpu_own_shader(render/shaders/fullscreen.vert fullscreen_vert)
    add_bbgpu_own_shader(render/shaders/present_encode.frag present_encode_frag)
    add_bbgpu_own_shader(games/shaders/inf_particle_sort.comp inf_particle_sort_comp)
    add_bbgpu_own_shader(games/shaders/inf_particle_sort.comp inf_particle_sort_verify_comp INF_SORT_VERIFY=1)
    add_bbgpu_own_shader(upscale/shaders/fsr1_easu.comp fsr1_easu_comp)
    add_bbgpu_own_shader(upscale/shaders/taa_sharpen.comp inf_fsr1_rcas_comp LDR_OUTPUT=1 INPUT_RGBA16F=1)
    add_bbgpu_own_shader(upscale/shaders/fsr4_color.comp fsr4_decode_comp)
    add_bbgpu_own_shader(upscale/shaders/inf_taa_fsr_store.comp inf_taa_fsr_store_comp)
    add_bbgpu_own_shader(render/shaders/buffer_multi_copy.comp buffer_multi_copy_comp)
    add_bbgpu_own_shader(render/shaders/atlas_decode.comp atlas_decode_comp)
    add_bbgpu_own_shader(render/shaders/occlusion_resolve.comp occlusion_resolve_comp)
    add_bbgpu_own_shader(render/shaders/gpu_timestamp.comp gpu_timestamp_comp)
    add_bbgpu_own_shader(render/shaders/indirect_guard.comp indirect_guard_comp)
    add_bbgpu_own_shader(render/shaders/indirect_draw_guard.comp indirect_draw_guard_comp)
    # The guest's low range (gpu/common/guest_layout.h): higher on native arm64 macOS.
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        add_bbgpu_own_shader(render/shaders/ready_flat_prep.comp ready_flat_prep_comp BINE_GUEST_LOW_MIN_GIB=512)
    else()
        add_bbgpu_own_shader(render/shaders/ready_flat_prep.comp ready_flat_prep_comp)
    endif()
    foreach(BPP IN ITEMS 8 16 32 64 96 128)
        add_bbgpu_own_shader(textures/shaders/detile.comp detile_micro_${BPP}_comp BITS_PER_PIXEL=${BPP} IS_MACRO_TILED=0)
        add_bbgpu_own_shader(textures/shaders/detile.comp detile_macro_${BPP}_comp BITS_PER_PIXEL=${BPP} IS_MACRO_TILED=1)
    endforeach()


    file(GLOB_RECURSE V2_TRANSLATOR_INPUTS CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/shader/*.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/shader/*.h
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/render/*.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/render/*.h
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/shader_v2*.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/shader_v2*.h
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/v2_vsharp_bind.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/v2_vsharp_bind.h
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/pipeline_compile_v2*.cpp)
    list(SORT V2_TRANSLATOR_INPUTS)
    string(REPLACE ";" "\n" V2_TRANSLATOR_LIST "${V2_TRANSLATOR_INPUTS}")
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/v2_translator_inputs.txt "${V2_TRANSLATOR_LIST}\n")
    set(V2_TRANSLATOR_HASH_HEADER ${BBGPU_SHADER_INCLUDE}/bbgpu/v2_translator_hash.h)
    add_custom_command(OUTPUT ${V2_TRANSLATOR_HASH_HEADER}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${BBGPU_SHADER_INCLUDE}/bbgpu
        COMMAND ${CMAKE_COMMAND} -DLIST=${CMAKE_CURRENT_BINARY_DIR}/v2_translator_inputs.txt
                -DOUT=${V2_TRANSLATOR_HASH_HEADER} -P ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/v2_translator_hash.cmake
        DEPENDS ${V2_TRANSLATOR_INPUTS} ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/v2_translator_hash.cmake VERBATIM)
    list(APPEND BBGPU_SHADER_HEADERS ${V2_TRANSLATOR_HASH_HEADER})
    add_custom_target(host_shaders DEPENDS ${BBGPU_SHADER_HEADERS})

    set(PS4_CORE_SHADER_RENDER_SOURCES
        gpu/platforms/ps4/render/gpl_spirv_indexed_cache.cpp
    gpu/platforms/ps4/render/gpl_state_cache.cpp
        gpu/platforms/ps4/render/shader_scan.cpp
        gpu/platforms/ps4/render/shader_scanner.cpp
        gpu/platforms/ps4/render/shader_psarc.cpp
        gpu/platforms/ps4/render/shader_ttdat.cpp
        gpu/platforms/ps4/render/shader_capture.cpp
        gpu/platforms/ps4/render/v2_frontend_cache.cpp
        gpu/platforms/ps4/render/v2_stage_synth.cpp)
    add_library(bine_ps4_shader STATIC
        ${PS4_SHADER_FRONTEND_SOURCES}
        gpu/platform/ps4_common.cpp
        gpu/platform/ps4_x86_decoder.cpp
        ${PS4_CORE_SHADER_RENDER_SOURCES})
    set_target_properties(bine_ps4_shader PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(bine_ps4_shader PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/resources
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/render
        PRIVATE
        ${BINE_SDK_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/layer
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/games
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/cp
        ${BBGPU_SHADER_INCLUDE}
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/gcn/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include
        ${SPIRV_HEADERS_INCLUDE_DIR})
    target_compile_definitions(bine_ps4_shader PRIVATE BOOST_ASIO_STANDALONE NDEBUG)
    target_compile_options(bine_ps4_shader PRIVATE -fno-omit-frame-pointer -Wno-deprecated-declarations -Wno-missing-field-initializers)
    target_link_libraries(bine_ps4_shader PUBLIC
        bine::shader_core
        Boost::headers
        magic_enum::magic_enum
        tsl::robin_map
        PkgConfig::XXHASH
        miniz::miniz
        Zydis::Zydis)

    file(GLOB BBGPU_COMMON_SOURCES CONFIGURE_DEPENDS gpu/common/*.cpp gpu/common/logging/*.cpp)
    file(GLOB BBGPU_SHIM_SOURCES CONFIGURE_DEPENDS gpu/shim/*.cpp gpu/shim/*/*.cpp)
    file(GLOB BBGPU_LAYER_SOURCES CONFIGURE_DEPENDS gpu/layer/*.cpp)
    file(GLOB BBGPU_CORE_MEM_TEX_BUF_SOURCES CONFIGURE_DEPENDS
        gpu/memory/*.cpp gpu/textures/*.cpp gpu/buffers/*.cpp)
    set(BBGPU_VULKAN_ADAPTER_SOURCES
        gpu/vulkan/vk_common.cpp
        gpu/vulkan/vulkan_abi_adapter.cpp)
    file(GLOB BBGPU_RENDER_SOURCES CONFIGURE_DEPENDS gpu/render/*.cpp)
    list(APPEND BBGPU_RENDER_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/direct_submit_batch.cpp)
    list(APPEND BBGPU_RENDER_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/target_view_directory.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/worker_inline_ops.cpp)
    list(APPEND BBGPU_RENDER_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/gpu/render/worker_command_stream.cpp)
    list(REMOVE_DUPLICATES BBGPU_RENDER_SOURCES)
    set(BBGPU_PS4_RENDER_SOURCES
        gpu/platforms/ps4/render/game_vk_idle_flush.cpp
        gpu/platforms/ps4/render/ready_admission_shadow.cpp
        gpu/platforms/ps4/render/shader_recipe_pack.cpp
        gpu/platforms/ps4/render/v2_ready_hook_traps.cpp
        gpu/platforms/ps4/render/inf_display_fsr1.cpp)
    file(GLOB BBGPU_UPSCALE_SOURCES CONFIGURE_DEPENDS gpu/upscale/*.cpp gpu/upscale/fsr411/*.cpp)
    set(BBGPU_CAPTURE_SOURCES
        gpu/capture/capture_abi_adapter.cpp)

    if (WIN32)
        set(BBGPU_LIBRARY_TYPE STATIC)
    else()
        set(BBGPU_LIBRARY_TYPE SHARED)
    endif()
    add_library(bbgpu ${BBGPU_LIBRARY_TYPE}
        ${BBGPU_COMMON_SOURCES}
        ${PS4_PLATFORM_SOURCES}
        ${BBGPU_SHIM_SOURCES}
        ${PS4_SHIM_SOURCES}
        ${GNMLIB_SOURCES}
        ${BBGPU_LAYER_SOURCES}
        ${GAME_SOURCES}
        ${CP_ONLY_SOURCES}
        ${GCN_SOURCES}
        ${BBGPU_CORE_MEM_TEX_BUF_SOURCES}
        ${BBGPU_VULKAN_ADAPTER_SOURCES}
        ${BBGPU_RENDER_SOURCES}
        ${BBGPU_PS4_RENDER_SOURCES}
        ${PS4_RESOURCES_SOURCES}
        ${BBGPU_UPSCALE_SOURCES}
        ${BBGPU_CAPTURE_SOURCES})
    add_dependencies(bbgpu host_shaders)
    if (BB_PGO_FLAGS)
        # ccache may rewrite checkout paths during instrumentation but bypass that
        # rewrite with -fprofile-use. GCC compares source locations in the profiles.
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        set(_bb_pgo_source_base "$ENV{CCACHE_BASEDIR}")
        if (NOT _bb_pgo_source_base)
            set(_bb_pgo_source_base "${CMAKE_CURRENT_SOURCE_DIR}")
        endif()
        set_property(TARGET bbgpu bine_ps4_shader PROPERTY CXX_COMPILER_LAUNCHER
            "${Python3_EXECUTABLE};${CMAKE_CURRENT_SOURCE_DIR}/scripts/pgo_compile.py;${_bb_pgo_source_base}")
        target_compile_options(bbgpu PRIVATE ${BB_PGO_FLAGS})
        target_compile_options(bine_ps4_shader PRIVATE ${BB_PGO_FLAGS})
        target_link_options(bbgpu PRIVATE ${BB_PGO_FLAGS})
        if (BB_PGO STREQUAL "gen" OR BB_PGO STREQUAL "generate")
            target_compile_definitions(bbgpu PRIVATE BB_PGO_GENERATE)
        else()
            # The training-only exit handler changes the init/window control flow.
            set_property(SOURCE gpu/shim/bbgpu.cpp APPEND PROPERTY
                COMPILE_OPTIONS -Wno-error=coverage-mismatch)
        endif()
    endif()
    set_target_properties(bbgpu PROPERTIES POSITION_INDEPENDENT_CODE ON OUTPUT_NAME "bbgpu")
    target_sources(bbgpu PRIVATE
        gpu/third_party/imgui/imgui.cpp
        gpu/third_party/imgui/imgui_draw.cpp
        gpu/third_party/imgui/imgui_tables.cpp
        gpu/third_party/imgui/imgui_widgets.cpp
        gpu/third_party/imgui/backends/imgui_impl_vulkan.cpp)
    set_source_files_properties(
        gpu/third_party/imgui/imgui.cpp
        gpu/third_party/imgui/imgui_draw.cpp
        gpu/third_party/imgui/imgui_tables.cpp
        gpu/third_party/imgui/imgui_widgets.cpp
        gpu/third_party/imgui/backends/imgui_impl_vulkan.cpp
        PROPERTIES COMPILE_OPTIONS "-fvisibility=hidden;-fvisibility-inlines-hidden")
    target_compile_definitions(bbgpu PRIVATE
        IMGUI_IMPL_VULKAN_NO_PROTOTYPES
        BB_FONT_PATH="${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/fonts/DejaVuSans.ttf"
        BOOST_ASIO_STANDALONE
        NDEBUG)
    set_source_files_properties(gpu/shim/bbport_overlay.cpp PROPERTIES
        OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/fonts/DejaVuSans.ttf")
    target_include_directories(bbgpu PRIVATE
        ${BINE_SDK_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/resources
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/render
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/layer
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/games
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/cp
        ${BBGPU_SHADER_INCLUDE}
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/gcn/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/lua
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/imgui
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/imgui/backends)
    target_compile_options(bbgpu PRIVATE
        -fno-omit-frame-pointer
        -Wno-deprecated-declarations
        -Wno-missing-field-initializers)
    if (NOT WIN32)
        target_compile_options(bbgpu PRIVATE -ftls-model=initial-exec)
    endif()
    if (APPLE)
        # The Linux interfaces under their Linux names (gpu/platform/macos) for this library too,
        # and, as --allow-shlib-undefined does on Linux, the runtime's symbols (runtime_*,
        # bb_fault_wait, bbcpu_*) come from the process that loads it.
        target_sources(bbgpu PRIVATE gpu/platform/macos/posix_macos.c)
        target_link_options(bbgpu PRIVATE -Wl,-undefined,dynamic_lookup)
    elseif (NOT WIN32)
        target_link_options(bbgpu PRIVATE -Wl,--allow-shlib-undefined)
        if (BB_NO_SEMANTIC_INTERPOSITION)
            target_compile_options(bbgpu PRIVATE -fno-semantic-interposition)
            target_link_options(bbgpu PRIVATE -Wl,-Bsymbolic-functions)
        endif()
    endif()
    target_link_libraries(bbgpu PUBLIC
        bine::core
        bine_ps4_shader
        Vulkan::Headers
        fmt::fmt
        Boost::headers
        magic_enum::magic_enum
        tsl::robin_map
        GPUOpen::VulkanMemoryAllocator
        PkgConfig::XXHASH
        PkgConfig::SDL3
        PkgConfig::FFMPEG
        miniz::miniz
        Zydis::Zydis)
    target_link_libraries(bbgpu PRIVATE
        bbport_lua
        ffx-vulkan::portable)
    if (NOT WIN32)
        target_link_libraries(bbgpu PUBLIC PkgConfig::X11)
    endif()
    if (GLSLANG_INCLUDE_DIR AND GLSLANG_LIBRARY AND GLSLANG_SPIRV_LIBRARY AND GLSLANG_LIMITS_LIBRARY)
        target_include_directories(bbgpu PRIVATE ${GLSLANG_INCLUDE_DIR})
        target_link_libraries(bbgpu PRIVATE ${GLSLANG_LIBRARY} ${GLSLANG_SPIRV_LIBRARY} ${GLSLANG_LIMITS_LIBRARY})
        target_compile_definitions(bbgpu PRIVATE BB_HAVE_MOD_PASSES=1)
    else()
        target_compile_definitions(bbgpu PRIVATE BB_HAVE_MOD_PASSES=0)
    endif()
    find_package(OpenSSL QUIET COMPONENTS Crypto)
    if (OpenSSL_FOUND)
        target_link_libraries(bbgpu PRIVATE OpenSSL::Crypto)
        target_compile_definitions(bbgpu PRIVATE BB_TROPHY_DECRYPT=1)
    endif()

    # Offline diagnostics over dumped programs and shader files: decode tables, CFG/IR, SPIR-V,
    # lane regions and per-program features. No GPU and no game; the sources are in tools/.
    # Built on demand:  cmake --build out/build --target decode-check v2-features
    set(BB_PS4_DIAGNOSTIC_INCLUDES
        ${BINE_SDK_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/render
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/games
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/cp
        ${BBGPU_SHADER_INCLUDE}
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/gcn/include)
    # SPIRV-Tools (and BB_HAVE_SPIRV_TOOLS) come through bine::shader_core, as in the core build.
    # decode-check and v2-features build against the current BbShaderScan C ABI. ir-check,
    # spirv-check and v2-lane-region-scan are kept in tools/ as sources only: they predate that
    # ABI (Cfg::FlowInst vs BineCfgFlowInst, the Translation fields) and spirv-check also needs
    # internal core headers that the BineCore install does not ship.
    function(add_ps4_diagnostic NAME SOURCE)
        add_executable(${NAME} EXCLUDE_FROM_ALL
            tools/${SOURCE}.cpp tests/test_gpu_runtime_stubs.cpp)
        target_compile_options(${NAME} PRIVATE
            -UNDEBUG -Wall -Wextra -Werror
            -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
        target_include_directories(${NAME} PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
        target_link_libraries(${NAME} PRIVATE bbgpu Threads::Threads)
    endfunction()
    add_ps4_diagnostic(decode-check decode_check)
    add_ps4_diagnostic(v2-features v2_features)

    add_executable(game-vk-hook-direct-test
        tests/test_game_vk_hook_direct.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(game-vk-hook-direct-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(game-vk-hook-direct-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(game-vk-hook-direct-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME game-vk-hook-direct-test COMMAND game-vk-hook-direct-test)

    add_executable(zero-cp-mirror-fast-forward-test
        tests/test_zero_cp_mirror_fast_forward.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(zero-cp-mirror-fast-forward-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(zero-cp-mirror-fast-forward-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(zero-cp-mirror-fast-forward-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME zero-cp-mirror-fast-forward-test COMMAND zero-cp-mirror-fast-forward-test)

    add_executable(v2-spirv-quality-test
        tests/test_v2_spirv_quality.cpp tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(v2-spirv-quality-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(v2-spirv-quality-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(v2-spirv-quality-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME v2-spirv-quality-test COMMAND v2-spirv-quality-test)

    add_executable(v2-aux-and-info-test
        tests/test_v2_aux_and_info.cpp tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(v2-aux-and-info-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(v2-aux-and-info-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(v2-aux-and-info-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME v2-aux-and-info-test COMMAND v2-aux-and-info-test)

    add_executable(dcb-dirty-row-cache-test
        tests/test_dcb_dirty_and_row_cache.cpp
        gpu/gcn/formats.cpp
        gpu/gcn/regs.cpp)
    target_compile_options(dcb-dirty-row-cache-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    target_include_directories(dcb-dirty-row-cache-test PRIVATE
        ${BB_PS4_DIAGNOSTIC_INCLUDES} . gpu/third_party/half/include)
    target_link_libraries(dcb-dirty-row-cache-test PRIVATE fmt::fmt bine::core)
    add_test(NAME dcb-dirty-row-cache-test COMMAND dcb-dirty-row-cache-test)

    add_executable(submit-coalescer-test
        tests/test_submit_coalescer.cpp
        gpu/render/submit_coalescer.cpp)
    target_compile_options(submit-coalescer-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    target_include_directories(submit-coalescer-test PRIVATE
        ${BB_PS4_DIAGNOSTIC_INCLUDES} . gpu/third_party/half/include)
    target_link_libraries(submit-coalescer-test PRIVATE fmt::fmt bine::core)
    add_test(NAME submit-coalescer-test COMMAND submit-coalescer-test)

    add_executable(wave2-audit-and-cpu-cuts-test
        tests/test_wave2_audit_and_cpu_cuts.cpp)
    target_compile_options(wave2-audit-and-cpu-cuts-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    target_include_directories(wave2-audit-and-cpu-cuts-test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim)
    target_link_libraries(wave2-audit-and-cpu-cuts-test PRIVATE Threads::Threads)
    add_test(NAME wave2-audit-and-cpu-cuts-test COMMAND wave2-audit-and-cpu-cuts-test)

    add_executable(compute-dispatch-cache-test
        tests/test_compute_dispatch_cache.cpp
        gpu/render/compute_dispatch_cache.cpp)
    target_compile_definitions(compute-dispatch-cache-test PRIVATE
        BINE_COMPUTE_CACHE_STANDALONE_TEST)
    target_compile_options(compute-dispatch-cache-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    target_include_directories(compute-dispatch-cache-test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim)
    add_test(NAME compute-dispatch-cache-test COMMAND compute-dispatch-cache-test)

    add_executable(task2-dgpu-200fps-test
        tests/test_task2_dgpu_120_to_200fps.cpp
        gpu/render/compute_dispatch_cache.cpp)
    target_compile_definitions(task2-dgpu-200fps-test PRIVATE
        BINE_COMPUTE_CACHE_STANDALONE_TEST)
    target_compile_options(task2-dgpu-200fps-test PRIVATE -UNDEBUG -Wall -Wextra -Werror -Wno-unused-value)
    target_include_directories(task2-dgpu-200fps-test PRIVATE
        ${BB_PS4_DIAGNOSTIC_INCLUDES} . gpu gpu/shim gpu/third_party/half/include)
    target_link_libraries(task2-dgpu-200fps-test PRIVATE fmt::fmt bine::core Threads::Threads)
    add_test(NAME task2-dgpu-200fps-test COMMAND task2-dgpu-200fps-test)

    add_executable(gnm-dcb-replace-test
        tests/test_gnm_dcb_replace.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(gnm-dcb-replace-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(gnm-dcb-replace-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(gnm-dcb-replace-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME gnm-dcb-replace-test COMMAND gnm-dcb-replace-test)

    add_executable(gnm-lib-ticket-and-regs-memo-test
        tests/test_gnm_lib_ticket_and_regs_memo.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(gnm-lib-ticket-and-regs-memo-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(gnm-lib-ticket-and-regs-memo-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(gnm-lib-ticket-and-regs-memo-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME gnm-lib-ticket-and-regs-memo-test COMMAND gnm-lib-ticket-and-regs-memo-test)

    if (BINE_PS4_BUILD_RUNTIME)
        add_executable(bb-probe src/probe.c)
        set_target_properties(bb-probe PROPERTIES
            C_STANDARD 11
            C_EXTENSIONS ON
            ENABLE_EXPORTS ON)
        target_include_directories(bb-probe PRIVATE
            ${BINE_SDK_INCLUDE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}
            src
            include
            third_party/LibAtrac9/C/src)
        target_compile_definitions(bb-probe PRIVATE BINE_STANDALONE_PS4)
        target_compile_options(bb-probe PRIVATE -Wall -Wextra -Werror)
        if (APPLE)
            # Every arm64 macOS executable is position independent; Mach-O spells $ORIGIN
            # @executable_path.
            target_link_options(bb-probe PRIVATE -Wl,-rpath,@executable_path -Wl,-rpath,@executable_path/gpu)
            # libbbgpu looks up the runtime's symbols (runtime_*, bb_*, bbcpu_*) in this executable at
            # load. GNU ld pulls the archive members a linked shared library needs; Apple's linker
            # takes only the members the executable itself references, so the archives go in whole.
            # ENABLE_EXPORTS adds no flag on Apple: -export_dynamic keeps those globals through LTO,
            # as -rdynamic does on Linux.
            target_link_options(bb-probe PRIVATE
                -Wl,-export_dynamic
                -Wl,-force_load,$<TARGET_FILE:bine_ps4_runtime_core>
                -Wl,-force_load,${BBCPU_DIR}/out/libbbcpu.a)
        elseif (NOT WIN32)
            target_link_options(bb-probe PRIVATE -no-pie -Wl,-rpath,$ORIGIN -Wl,-rpath,$ORIGIN/gpu)
        endif()
        target_link_libraries(bb-probe PRIVATE
            bbgpu
            bine_ps4_runtime_core
            ${BBCPU_LIBRARIES}
            bine_ps4_atrac9
            PkgConfig::SDL3
            Vulkan::Vulkan
            ZLIB::ZLIB
            Threads::Threads
            ${CMAKE_DL_LIBS}
            $<$<NOT:$<BOOL:${WIN32}>>:m>)

        add_executable(sema-test tests/test_sema.c)
        set_target_properties(sema-test PROPERTIES
            C_STANDARD 11
            C_EXTENSIONS ON
            ENABLE_EXPORTS ON)
        target_include_directories(sema-test PRIVATE
            ${BINE_SDK_INCLUDE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}
            src
            include)
        target_compile_definitions(sema-test PRIVATE BINE_STANDALONE_PS4)
        target_compile_options(sema-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
        if (NOT WIN32)
            target_link_options(sema-test PRIVATE -Wl,-rpath,$ORIGIN -Wl,-rpath,$ORIGIN/gpu)
        endif()
        target_link_libraries(sema-test PRIVATE
            bbgpu
            bine_ps4_runtime_core
            bine_ps4_atrac9
            PkgConfig::SDL3
            Vulkan::Vulkan
            ZLIB::ZLIB
            Threads::Threads
            ${CMAKE_DL_LIBS}
            $<$<NOT:$<BOOL:${WIN32}>>:m>)
        if (BINE_ARM64)
            # Native arm64: the runtime core calls into bbcpu (guest calls, guest code ranges).
            # bbcpu reads bb_image_base weakly (bb-probe defines it); there is no image here.
            target_link_libraries(sema-test PRIVATE ${BBCPU_LIBRARIES})
            target_link_options(sema-test PRIVATE -Wl,-U,_bb_image_base)
        endif()
        add_test(NAME sema-test COMMAND sema-test)
    endif()

    add_executable(task2-compact-regs-hook-direct-test
        tests/test_task2_compact_regs_hook_direct.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(task2-compact-regs-hook-direct-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(task2-compact-regs-hook-direct-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(task2-compact-regs-hook-direct-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME task2-compact-regs-hook-direct-test COMMAND task2-compact-regs-hook-direct-test)
    set_tests_properties(task2-compact-regs-hook-direct-test PROPERTIES
        ENVIRONMENT "BB_GAME_VK_DIRECT=1")

    add_executable(hook-direct-auto-fallback-test
        tests/test_hook_direct_auto_fallback.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(hook-direct-auto-fallback-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(hook-direct-auto-fallback-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(hook-direct-auto-fallback-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME hook-direct-auto-fallback-test COMMAND hook-direct-auto-fallback-test)

    # run.sh and the launcher query the host's GPU, displays, gamepads and input with this tool.
    add_executable(bb-gpu-capabilities tools/gpu_capabilities.c)
    set_target_properties(bb-gpu-capabilities PROPERTIES C_STANDARD 11 C_EXTENSIONS ON)
    target_compile_options(bb-gpu-capabilities PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(bb-gpu-capabilities PRIVATE Vulkan::Vulkan PkgConfig::SDL3)

    add_executable(task3-draw-fast-inline-push-test
        tests/test_task3_draw_fast_inline_push.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(task3-draw-fast-inline-push-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(task3-draw-fast-inline-push-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(task3-draw-fast-inline-push-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME task3-draw-fast-inline-push-test COMMAND task3-draw-fast-inline-push-test)

    add_executable(d1-multidraw-test
        tests/test_d1_multidraw.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(d1-multidraw-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(d1-multidraw-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(d1-multidraw-test PRIVATE bbgpu Threads::Threads
        $<$<TARGET_EXISTS:SPIRV-Tools-static>:SPIRV-Tools-static>
        $<$<TARGET_EXISTS:SPIRV-Tools>:SPIRV-Tools>)
    add_test(NAME d1-multidraw-test COMMAND d1-multidraw-test)

    add_executable(v2-ready-dgpu-coherence-test
        tests/test_v2_ready_dgpu_coherence.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(v2-ready-dgpu-coherence-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(v2-ready-dgpu-coherence-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(v2-ready-dgpu-coherence-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME v2-ready-dgpu-coherence-test COMMAND v2-ready-dgpu-coherence-test)

    add_executable(pipeline-gpl-test
        tests/test_pipeline_gpl.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(pipeline-gpl-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(pipeline-gpl-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(pipeline-gpl-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME pipeline-gpl-test COMMAND pipeline-gpl-test)

    add_executable(shader-scanner-test
        tests/test_shader_scanner.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(shader-scanner-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(shader-scanner-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(shader-scanner-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME shader-scanner-test COMMAND shader-scanner-test)

    add_executable(v2-stage-synth-test
        tests/test_v2_stage_synth.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(v2-stage-synth-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(v2-stage-synth-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(v2-stage-synth-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME v2-stage-synth-test COMMAND v2-stage-synth-test)

    add_executable(upscale-adapter-test
        tests/test_upscale_adapter.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(upscale-adapter-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(upscale-adapter-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(upscale-adapter-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME upscale-adapter-test COMMAND upscale-adapter-test)

    add_executable(game-profile-env-init-order-test
        tests/test_game_profile_env_init_order.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(game-profile-env-init-order-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(game-profile-env-init-order-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(game-profile-env-init-order-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME game-profile-env-init-order-test COMMAND game-profile-env-init-order-test)
endif()

add_executable(task1-sys-sync-zerocp-test
    tests/test_task1_sys_sync_zerocp.cpp
    gpu/cp/zero_cp_assembler.cpp
    gpu/cp/zero_cp_records.cpp
    gpu/render/shader_hle.cpp
    gpu/render/v2_ready_reads.cpp
    gpu/render/v2_bind_tables.cpp
    gpu/memory/chunk_epoch.cpp
    gpu/shim/bine_host_bridge.cpp
    gpu/shim/bbport_contributors.cpp)
target_compile_definitions(task1-sys-sync-zerocp-test PRIVATE
    BINE_TASK1_STANDALONE_TEST)
target_compile_options(task1-sys-sync-zerocp-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(task1-sys-sync-zerocp-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
target_link_libraries(task1-sys-sync-zerocp-test PRIVATE PkgConfig::XXHASH Threads::Threads)
add_test(NAME task1-sys-sync-zerocp-test COMMAND task1-sys-sync-zerocp-test)

if (NOT TARGET Vulkan::Headers)
    find_package(Vulkan REQUIRED)
endif()

if ((_bine_ps4_full_engine OR BINE_CORE_DIR) AND NOT TARGET bine::core)
    find_package(BineCore CONFIG QUIET)
endif()
if (TARGET bine::core)
    set(BINE_PS4_RENDER_ABI_LIBS bine::core ${CMAKE_DL_LIBS})
else()
    set(BINE_PS4_RENDER_ABI_LIBS ${CMAKE_DL_LIBS})
endif()

add_executable(wave5-direct-submit-and-zcp-pool-test
    tests/test_wave5_direct_submit_and_zcp_pool.cpp
    gpu/render/direct_submit_batch.cpp
    gpu/cp/zero_cp_assembler.cpp
    gpu/cp/zero_cp_records.cpp)
target_compile_options(wave5-direct-submit-and-zcp-pool-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave5-direct-submit-and-zcp-pool-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
target_link_libraries(wave5-direct-submit-and-zcp-pool-test PRIVATE
    Boost::headers
    fmt::fmt
    Threads::Threads
    Vulkan::Headers
    ${BINE_PS4_RENDER_ABI_LIBS})
if (TARGET bine::core)
    add_test(NAME wave5-direct-submit-and-zcp-pool-test COMMAND wave5-direct-submit-and-zcp-pool-test)
endif()

add_executable(wave5-inline-eop-dma-target-dir-test
    tests/test_wave5_inline_eop_dma_target_dir.cpp
    gpu/render/target_view_directory.cpp
    gpu/render/worker_inline_ops.cpp)
target_compile_options(wave5-inline-eop-dma-target-dir-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave5-inline-eop-dma-target-dir-test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim)
target_link_libraries(wave5-inline-eop-dma-target-dir-test PRIVATE Vulkan::Headers Threads::Threads)
add_test(NAME wave5-inline-eop-dma-target-dir-test COMMAND wave5-inline-eop-dma-target-dir-test)

add_executable(wave5-primary-worker-streams-test
    tests/test_wave5_primary_worker_streams.cpp
    gpu/render/worker_command_stream.cpp
    gpu/render/compute_dispatch_cache.cpp
    gpu/gcn/regs.cpp
    gpu/memory/chunk_epoch.cpp
    gpu/shim/bine_host_bridge.cpp)
target_compile_definitions(wave5-primary-worker-streams-test PRIVATE
    BINE_COMPUTE_CACHE_STANDALONE_TEST
    BINE_PRIMARY_STREAM_STANDALONE_TEST)
target_compile_options(wave5-primary-worker-streams-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave5-primary-worker-streams-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
target_link_libraries(wave5-primary-worker-streams-test PRIVATE Vulkan::Headers PkgConfig::XXHASH Threads::Threads)
add_test(NAME wave5-primary-worker-streams-test COMMAND wave5-primary-worker-streams-test)

add_executable(wave6-zero-overhead-primary-pool-test
    tests/test_wave6_zero_overhead_primary_pool.cpp
    gpu/render/direct_submit_batch.cpp
    gpu/render/worker_command_stream.cpp
    gpu/render/target_view_directory.cpp
    gpu/render/worker_inline_ops.cpp
    gpu/render/compute_dispatch_cache.cpp
    gpu/gcn/regs.cpp
    gpu/memory/chunk_epoch.cpp
    gpu/shim/bine_host_bridge.cpp)
target_compile_definitions(wave6-zero-overhead-primary-pool-test PRIVATE
    BINE_COMPUTE_CACHE_STANDALONE_TEST)
target_compile_options(wave6-zero-overhead-primary-pool-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave6-zero-overhead-primary-pool-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
target_link_libraries(wave6-zero-overhead-primary-pool-test PRIVATE Vulkan::Headers PkgConfig::XXHASH Threads::Threads ${BINE_PS4_RENDER_ABI_LIBS})
if (TARGET bine::core)
    add_test(NAME wave6-zero-overhead-primary-pool-test COMMAND wave6-zero-overhead-primary-pool-test)
endif()

add_executable(wave7b-async-submit-present-test
    tests/test_wave7b_async_submit_present.cpp
    gpu/render/direct_submit_batch.cpp
    gpu/shim/bine_host_bridge.cpp)
target_compile_options(wave7b-async-submit-present-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave7b-async-submit-present-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
target_link_libraries(wave7b-async-submit-present-test PRIVATE
    Boost::headers
    Threads::Threads
    Vulkan::Headers
    ${BINE_PS4_RENDER_ABI_LIBS})
if (TARGET bine::core)
    add_test(NAME wave7b-async-submit-present-test COMMAND wave7b-async-submit-present-test)
endif()

add_executable(wave6-direct-hle-no-pm4-test
    tests/test_wave6_direct_hle_no_pm4.cpp
    gpu/gnm_lib/gnm_hle_direct_state.cpp
    gpu/gcn/regs.cpp
    gpu/shim/bine_host_bridge.cpp)
target_compile_options(wave6-direct-hle-no-pm4-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave6-direct-hle-no-pm4-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
target_link_libraries(wave6-direct-hle-no-pm4-test PRIVATE Threads::Threads)
add_test(NAME wave6-direct-hle-no-pm4-test COMMAND wave6-direct-hle-no-pm4-test)

if (TARGET bbgpu)
    add_executable(wave6-direct-bindless-no-prep-test
        tests/test_wave6_direct_bindless_no_prep.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(wave6-direct-bindless-no-prep-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(wave6-direct-bindless-no-prep-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(wave6-direct-bindless-no-prep-test PRIVATE bbgpu Threads::Threads)
else()
    add_executable(wave6-direct-bindless-no-prep-test
        tests/test_wave6_direct_bindless_no_prep.cpp
        gpu/render/v2_direct_bindless_row.cpp
        gpu/render/v2_ready_reads.cpp
        gpu/render/v2_bind_tables.cpp
        gpu/memory/chunk_epoch.cpp
        gpu/shim/bine_host_bridge.cpp
        gpu/shim/bbport_contributors.cpp)
    target_compile_definitions(wave6-direct-bindless-no-prep-test PRIVATE
        BINE_TASK1_STANDALONE_TEST
        BINE_DIRECT_BINDLESS_STANDALONE_TEST)
    target_compile_options(wave6-direct-bindless-no-prep-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    target_include_directories(wave6-direct-bindless-no-prep-test PRIVATE
        ${BINE_SDK_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/gcn/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include
        ${SPIRV_HEADERS_INCLUDE_DIR})
    target_link_libraries(wave6-direct-bindless-no-prep-test PRIVATE
        Vulkan::Headers PkgConfig::XXHASH Threads::Threads)
endif()
add_test(NAME wave6-direct-bindless-no-prep-test COMMAND wave6-direct-bindless-no-prep-test)

if (TARGET bbgpu)
    add_executable(wave7b-session-flags-fast-env-test
        tests/test_wave7b_session_flags_fast_env.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(wave7b-session-flags-fast-env-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(wave7b-session-flags-fast-env-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(wave7b-session-flags-fast-env-test PRIVATE bbgpu Threads::Threads)
else()
    add_executable(wave7b-session-flags-fast-env-test
        tests/test_wave7b_session_flags_fast_env.cpp
        gpu/gcn/regs.cpp
        gpu/memory/chunk_epoch.cpp
        gpu/shim/bine_host_bridge.cpp
        gpu/shim/bbport_contributors.cpp)
    target_compile_definitions(wave7b-session-flags-fast-env-test PRIVATE
        BINE_WAVE7B_STANDALONE_TEST)
    target_compile_options(wave7b-session-flags-fast-env-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    target_include_directories(wave7b-session-flags-fast-env-test PRIVATE
        ${BINE_SDK_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/gcn/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include
        ${SPIRV_HEADERS_INCLUDE_DIR})
    target_link_libraries(wave7b-session-flags-fast-env-test PRIVATE
        Vulkan::Headers PkgConfig::XXHASH Threads::Threads)
endif()
add_test(NAME wave7b-session-flags-fast-env-test COMMAND wave7b-session-flags-fast-env-test)

add_executable(wave8-narrow-barriers-dcc-store-none-test
    tests/test_wave8_narrow_barriers_dcc_store_none.cpp
    gpu/render/worker_command_stream.cpp
    gpu/render/target_view_directory.cpp
    gpu/render/worker_inline_ops.cpp
    gpu/render/compute_dispatch_cache.cpp
    gpu/gcn/regs.cpp
    gpu/memory/chunk_epoch.cpp
    gpu/shim/bine_host_bridge.cpp)
target_compile_definitions(wave8-narrow-barriers-dcc-store-none-test PRIVATE
    BINE_COMPUTE_CACHE_STANDALONE_TEST)
target_compile_options(wave8-narrow-barriers-dcc-store-none-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave8-narrow-barriers-dcc-store-none-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
target_link_libraries(wave8-narrow-barriers-dcc-store-none-test PRIVATE Vulkan::Headers PkgConfig::XXHASH Threads::Threads)
add_test(NAME wave8-narrow-barriers-dcc-store-none-test COMMAND wave8-narrow-barriers-dcc-store-none-test)

if (TARGET bbgpu)
    add_executable(fire-fog-flicker-fixes-test
        tests/test_fire_fog_flicker_fixes.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(fire-fog-flicker-fixes-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(fire-fog-flicker-fixes-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(fire-fog-flicker-fixes-test PRIVATE bbgpu Threads::Threads)
else()
    add_executable(fire-fog-flicker-fixes-test
        tests/test_fire_fog_flicker_fixes.cpp
        gpu/render/worker_command_stream.cpp
        gpu/render/target_view_directory.cpp
        gpu/render/worker_inline_ops.cpp
        gpu/render/compute_dispatch_cache.cpp
        gpu/gcn/regs.cpp
        gpu/memory/chunk_epoch.cpp
        gpu/shim/bine_host_bridge.cpp)
    target_compile_definitions(fire-fog-flicker-fixes-test PRIVATE
        BINE_FIRE_FOG_STANDALONE_TEST
        BINE_COMPUTE_CACHE_STANDALONE_TEST)
    target_compile_options(fire-fog-flicker-fixes-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    target_include_directories(fire-fog-flicker-fixes-test PRIVATE
        ${BINE_SDK_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
    target_link_libraries(fire-fog-flicker-fixes-test PRIVATE Vulkan::Headers PkgConfig::XXHASH Threads::Threads)
endif()
add_test(NAME fire-fog-flicker-fixes-test COMMAND fire-fog-flicker-fixes-test)

add_executable(wave7b-layer-snapshot-raster-flags-test
    tests/test_wave7b_layer_snapshot_raster_flags.cpp
    gpu/render/target_view_directory.cpp)
target_compile_definitions(wave7b-layer-snapshot-raster-flags-test PRIVATE
    BINE_WAVE7B3_STANDALONE_TEST)
target_compile_options(wave7b-layer-snapshot-raster-flags-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave7b-layer-snapshot-raster-flags-test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim)
target_link_libraries(wave7b-layer-snapshot-raster-flags-test PRIVATE Vulkan::Headers Threads::Threads)
add_test(NAME wave7b-layer-snapshot-raster-flags-test COMMAND wave7b-layer-snapshot-raster-flags-test)

add_executable(wave9a-eop-flip-latency-test
    tests/test_wave9a_eop_flip_latency.cpp
    gpu/render/submit_coalescer.cpp
    gpu/platform/interrupts.cpp
    gpu/platform/videoout/videoout.cpp
    gpu/platform/videoout/display.cpp
    gpu/shim/bine_host_bridge.cpp)
target_compile_options(wave9a-eop-flip-latency-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave9a-eop-flip-latency-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/cp
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/gcn/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
target_link_libraries(wave9a-eop-flip-latency-test PRIVATE
    fmt::fmt
    Threads::Threads
    ${BINE_PS4_RENDER_ABI_LIBS})
if (TARGET bine::core)
    add_test(NAME wave9a-eop-flip-latency-test COMMAND wave9a-eop-flip-latency-test)
endif()

add_executable(wave9b-vblank-deadline-test
    tests/test_wave9b_vblank_deadline.cpp
    gpu/platform/videoout/display.cpp
    gpu/platform/videoout/videoout.cpp
    gpu/platform/kernel/event_queue.cpp
    gpu/platform/interrupts.cpp
    gpu/platform/ps4_common.cpp
    gpu/platforms/ps4/shim/bbport_frame_rate.cpp
    gpu/shim/bine_host_bridge.cpp)
target_compile_options(wave9b-vblank-deadline-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_include_directories(wave9b-vblank-deadline-test PRIVATE
    ${BINE_SDK_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
    ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include)
target_link_libraries(wave9b-vblank-deadline-test PRIVATE fmt::fmt Threads::Threads)
add_test(NAME wave9b-vblank-deadline-test COMMAND wave9b-vblank-deadline-test)

if (TARGET bbgpu)
    add_executable(wave9c-submit-latency-and-dedup-test
        tests/test_wave9c_submit_latency_and_dedup.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(wave9c-submit-latency-and-dedup-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(wave9c-submit-latency-and-dedup-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(wave9c-submit-latency-and-dedup-test PRIVATE bbgpu Threads::Threads)
else()
    add_executable(wave9c-submit-latency-and-dedup-test
        tests/test_wave9c_submit_latency_and_dedup.cpp
        gpu/render/direct_submit_batch.cpp
        gpu/render/submit_mutex.cpp
        gpu/render/v2_direct_bindless_row.cpp
        gpu/render/v2_ready_reads.cpp
        gpu/render/v2_bind_tables.cpp
        gpu/memory/chunk_epoch.cpp
        gpu/shim/bbport_copy.cpp
        gpu/shim/bine_host_bridge.cpp
        gpu/shim/bbport_contributors.cpp)
    target_compile_definitions(wave9c-submit-latency-and-dedup-test PRIVATE
        BINE_TASK1_STANDALONE_TEST
        BINE_DIRECT_BINDLESS_STANDALONE_TEST
        BINE_WAVE9C_STANDALONE_TEST)
    target_compile_options(wave9c-submit-latency-and-dedup-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    target_include_directories(wave9c-submit-latency-and-dedup-test PRIVATE
        ${BINE_SDK_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/platforms/ps4
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/shim
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/gcn/include
        ${CMAKE_CURRENT_SOURCE_DIR}/gpu/third_party/half/include
        ${SPIRV_HEADERS_INCLUDE_DIR})
    target_link_libraries(wave9c-submit-latency-and-dedup-test PRIVATE
        Boost::headers fmt::fmt Vulkan::Headers PkgConfig::XXHASH Threads::Threads ${BINE_PS4_RENDER_ABI_LIBS})
endif()
if (TARGET bbgpu OR TARGET bine::core)
    add_test(NAME wave9c-submit-latency-and-dedup-test COMMAND wave9c-submit-latency-and-dedup-test)
endif()

if (TARGET bbgpu)
    add_executable(dgpu-200fps-fixes-test
        tests/test_dgpu_200fps_fixes.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(dgpu-200fps-fixes-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter -Wno-narrowing)
    target_include_directories(dgpu-200fps-fixes-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(dgpu-200fps-fixes-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME dgpu-200fps-fixes-test COMMAND dgpu-200fps-fixes-test)

    add_executable(v2-ready-cache-and-dynamic-bda-test
        tests/test_v2_ready_cache_and_dynamic_bda.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(v2-ready-cache-and-dynamic-bda-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(v2-ready-cache-and-dynamic-bda-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(v2-ready-cache-and-dynamic-bda-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME v2-ready-cache-and-dynamic-bda-test COMMAND v2-ready-cache-and-dynamic-bda-test)
    add_executable(v2-tasks-5-7-test
        tests/test_v2_tasks_5_7.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(v2-tasks-5-7-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(v2-tasks-5-7-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(v2-tasks-5-7-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME v2-tasks-5-7-test COMMAND v2-tasks-5-7-test)

    set_tests_properties(
        v2-spirv-quality-test
        v2-aux-and-info-test
        v2-ready-cache-and-dynamic-bda-test
        v2-tasks-5-7-test
        PROPERTIES ENVIRONMENT "BB_SHADER_V2_VALIDATE=1")

    add_executable(hle-reg-runs-and-obs-test
        tests/test_hle_reg_runs_and_obs.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(hle-reg-runs-and-obs-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(hle-reg-runs-and-obs-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(hle-reg-runs-and-obs-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME hle-reg-runs-and-obs-test COMMAND hle-reg-runs-and-obs-test)

    add_executable(hle-exact-gaps-and-stage-reuse-test
        tests/test_hle_exact_gaps_and_stage_reuse.cpp
        tests/test_gpu_runtime_stubs.cpp)
    target_compile_options(hle-exact-gaps-and-stage-reuse-test PRIVATE
        -UNDEBUG -Wall -Wextra -Werror
        -Wno-class-memaccess -Wno-reorder -Wno-unused-parameter)
    target_include_directories(hle-exact-gaps-and-stage-reuse-test PRIVATE ${BB_PS4_DIAGNOSTIC_INCLUDES})
    target_link_libraries(hle-exact-gaps-and-stage-reuse-test PRIVATE bbgpu Threads::Threads)
    add_test(NAME hle-exact-gaps-and-stage-reuse-test COMMAND hle-exact-gaps-and-stage-reuse-test)
endif()

# The repository root holds VERSION, which on case-insensitive disks (the macOS default)
# answers libc++'s #include <version>. Test programs that put the root on the include path
# get it as an -iquote directory instead: the same lookup for "gpu/...", none for <...>.
if (APPLE)
    get_property(_bine_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach (_t IN LISTS _bine_targets)
        get_target_property(_type ${_t} TYPE)
        if (NOT _type STREQUAL "EXECUTABLE")
            continue()
        endif()
        get_target_property(_dirs ${_t} INCLUDE_DIRECTORIES)
        if (NOT _dirs)
            continue()
        endif()
        set(_kept "")
        set(_root OFF)
        foreach (_d IN LISTS _dirs)
            get_filename_component(_abs "${_d}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
            if (_abs STREQUAL CMAKE_CURRENT_SOURCE_DIR)
                set(_root ON)
            else()
                list(APPEND _kept "${_d}")
            endif()
        endforeach()
        if (_root)
            set_property(TARGET ${_t} PROPERTY INCLUDE_DIRECTORIES "${_kept}")
            target_compile_options(${_t} PRIVATE -iquote ${CMAKE_CURRENT_SOURCE_DIR})
        endif()
    endforeach()

    # Standalone tests written against Linux interfaces (memfd_create, cpu_set_t, SCHED_IDLE,
    # pthread_getcpuclockid), x86 inline assembly, or only built with GCC so far: not built on macOS, and listed
    # by ctest as disabled rather than left out.
    set(_bine_tests_not_on_macos
        zero-cp-assembler-test
        task1-sys-sync-zerocp-test
        wave5-direct-submit-and-zcp-pool-test
        wave5-primary-worker-streams-test
        wave6-direct-bindless-no-prep-test
        wave6-direct-hle-no-pm4-test
        wave6-zero-overhead-primary-pool-test
        wave7b-async-submit-present-test
        wave7b-session-flags-fast-env-test
        wave8-narrow-barriers-dcc-store-none-test
        wave9a-eop-flip-latency-test
        wave9b-vblank-deadline-test
        wave9c-submit-latency-and-dedup-test
        fire-fog-flicker-fixes-test
        gnm-dcb-replace-test
        task3-draw-fast-inline-push-test
        dgpu-200fps-fixes-test
        # Open on macOS: upscale-adapter-test needs a device with nullDescriptor, which MoltenVK
        # lacks; v2-aux-and-info-test's fragment case reads its T# and S# as zeros.
        upscale-adapter-test
        v2-aux-and-info-test)
    foreach (_t IN LISTS _bine_tests_not_on_macos)
        if (TARGET ${_t})
            set_target_properties(${_t} PROPERTIES EXCLUDE_FROM_ALL ON)
        endif()
        if (TEST ${_t})
            set_tests_properties(${_t} PROPERTIES DISABLED ON)
        endif()
    endforeach()
endif()
