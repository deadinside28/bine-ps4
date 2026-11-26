// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine: metadata for the active guest executable (serial, title, compiled SDK version, param.sfo).
#pragma once

#include <string>
#include <string_view>
#include <utility>

#include "common/bit_field.h"
#include "common/types.h"

namespace Common {

namespace Detail {
consteval u32 EncodeSdkVersion(u32 major, u32 minor) noexcept {
    return (major << 24) | (minor << 16);
}
} // namespace Detail

#define BINE_SFO_FLAG(bit_pos, member_name) BitField<(bit_pos), 1, u32> member_name

/// Decoded param.sfo ATTRIBUTE bitmask.
union PSFAttributes {
    u32 raw{};
    BINE_SFO_FLAG(31, display_location);
    BINE_SFO_FLAG(29, support_hdr);
    BINE_SFO_FLAG(26, require_ps_vr);
    BINE_SFO_FLAG(23, support_neo_mode);
    BINE_SFO_FLAG(16, seven_cpu_mode);
    BINE_SFO_FLAG(15, six_cpu_mode);
    BINE_SFO_FLAG(14, support_ps_vr);
    BINE_SFO_FLAG(10, disable_hdcp_non_game);
    BINE_SFO_FLAG(9, enable_hdcp);
    BINE_SFO_FLAG(8, special_res_ps_button_suspend);
    BINE_SFO_FLAG(6, override_share_menu);
    BINE_SFO_FLAG(5, enter_button_system);
    BINE_SFO_FLAG(4, ps_button_suspend);
    BINE_SFO_FLAG(3, support_stereoscopic_3d);
    BINE_SFO_FLAG(2, ps_move_warning);
    BINE_SFO_FLAG(1, enter_button_cross);
    BINE_SFO_FLAG(0, support_initial_user_logout);
};
static_assert(sizeof(PSFAttributes) == sizeof(u32));

#undef BINE_SFO_FLAG

class ElfInfo {
public:
    static constexpr u32 FW_550 = Detail::EncodeSdkVersion(5, 0x50);
    static constexpr u32 FW_500 = Detail::EncodeSdkVersion(5, 0x00);
    static constexpr u32 FW_450 = Detail::EncodeSdkVersion(4, 0x50);
    static constexpr u32 FW_400 = Detail::EncodeSdkVersion(4, 0x00);
    static constexpr u32 FW_350 = Detail::EncodeSdkVersion(3, 0x50);
    static constexpr u32 FW_300 = Detail::EncodeSdkVersion(3, 0x00);
    static constexpr u32 FW_250 = Detail::EncodeSdkVersion(2, 0x50);
    static constexpr u32 FW_200 = Detail::EncodeSdkVersion(2, 0x00);
    static constexpr u32 FW_170 = Detail::EncodeSdkVersion(1, 0x70);
    static constexpr u32 FW_150 = Detail::EncodeSdkVersion(1, 0x50);
    static constexpr u32 FW_100 = Detail::EncodeSdkVersion(1, 0x00);

    static ElfInfo& Instance() {
        static ElfInfo singleton;
        return singleton;
    }

    void Set(std::string serial, std::string game_title, u32 sdk, u32 attributes) {
        game_serial_ = std::move(serial);
        title_ = std::move(game_title);
        sdk_ver_ = sdk;
        psf_attributes_.raw = attributes;
    }

    [[nodiscard]] const PSFAttributes& GetPSFAttributes() const noexcept {
        return psf_attributes_;
    }
    [[nodiscard]] u32 CompiledSdkVer() const noexcept {
        return sdk_ver_;
    }
    [[nodiscard]] std::string_view Title() const noexcept {
        return title_;
    }
    [[nodiscard]] std::string_view GameSerial() const noexcept {
        return game_serial_;
    }

private:
    PSFAttributes psf_attributes_{};
    u32 sdk_ver_ = 0;
    std::string title_;
    std::string game_serial_{"UNKNOWN"};
};

} // namespace Common
