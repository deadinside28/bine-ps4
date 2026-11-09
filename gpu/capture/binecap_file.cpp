// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#include "capture/binecap.h"

#include <fstream>
namespace BineCap {

bool Save(const std::string& path, const File& file, std::string* error) {
    std::vector<u8> data;
    if (!Serialize(file, data, error)) {
        return false;
    }
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        if (error != nullptr) {
            *error = "cannot open " + path + " for writing";
        }
        return false;
    }
    stream.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    if (!stream) {
        if (error != nullptr) {
            *error = "failed to write " + path;
        }
        return false;
    }
    return true;
}

bool Load(const std::string& path, File& out, std::string* error) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        if (error != nullptr) {
            *error = "cannot open " + path;
        }
        return false;
    }
    const std::streamoff size = stream.tellg();
    if (size <= 0 || u64(size) > MaxFileBytes) {
        if (error != nullptr) {
            *error = "file size is out of range";
        }
        return false;
    }
    std::vector<u8> data(static_cast<size_t>(size));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()));
    if (!stream) {
        if (error != nullptr) {
            *error = "failed to read " + path;
        }
        return false;
    }
    return Deserialize(data, out, error);
}

} // namespace BineCap
