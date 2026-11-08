// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bine game knowledge profiles: one TOML file per game says what the game's content means to a
// mod (docs/MODDING.md). The mechanism is the port's; the knowledge is the game's, so it lives
// in profiles/<game>.toml and not in this code. A file is data only: no addresses, no PS4
// concepts, no executable bytes beyond a function's byte signature. Programs are named by the
// content hash the translator already uses; a mod asks for "grass" and the profile answers
// which program that is.
#include "game_profile.h"

#include "shim/bb_env.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace Game {
namespace {

constexpr std::size_t MaxProfileBytes = 1u << 20;
// A broken file must not take the game down: a 1 MiB run of "[[[" or "[a.b.b...]" would
// otherwise recurse through the value tree until the stack ends (its destructor too).
constexpr int MaxValueDepth = 32;
constexpr std::size_t MaxTableDepth = 32;

struct KnowledgeFile {
    bool loaded = false;
    std::string path;
    ProfileValue root;
};

KnowledgeFile knowledge;

bool Failure(std::string& error, std::string text) {
    error = std::move(text);
    return false;
}

ProfileValue Table() {
    ProfileValue value;
    value.type = ProfileValueType::Table;
    return value;
}

bool Empty(const ProfileValue& value) {
    switch (value.type) {
    case ProfileValueType::String:
        return value.text.empty();
    case ProfileValueType::Array:
        return value.array.empty();
    case ProfileValueType::Table:
        return value.table.empty();
    case ProfileValueType::None:
        return true;
    default:
        return false;
    }
}

std::string Trim(std::string_view text) {
    std::size_t first = 0;
    while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) {
        ++first;
    }
    std::size_t last = text.size();
    while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) {
        --last;
    }
    return std::string(text.substr(first, last - first));
}

/// The line without its `#` comment; `#` inside a quoted string is text.
std::string StripComment(std::string_view line) {
    char quote = 0;
    bool escape = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quote != 0) {
            if (escape) {
                escape = false;
            } else if (c == '\\' && quote == '"') {
                escape = true;
            } else if (c == quote) {
                quote = 0;
            }
            continue;
        }
        if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '#') {
            return std::string(line.substr(0, i));
        }
    }
    return std::string(line);
}

/// Whether every `[` of a value (outside quotes) has its `]`: a value may continue on the next
/// line, as TOML arrays do.
bool BracketsClosed(std::string_view text) {
    int depth = 0;
    char quote = 0;
    bool escape = false;
    for (const char c : text) {
        if (quote != 0) {
            if (escape) {
                escape = false;
            } else if (c == '\\' && quote == '"') {
                escape = true;
            } else if (c == quote) {
                quote = 0;
            }
            continue;
        }
        if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '[') {
            ++depth;
        } else if (c == ']') {
            --depth;
        }
    }
    return depth <= 0;
}

std::size_t FindOutsideQuotes(std::string_view text, char wanted) {
    char quote = 0;
    bool escape = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (quote != 0) {
            if (escape) {
                escape = false;
            } else if (c == '\\' && quote == '"') {
                escape = true;
            } else if (c == quote) {
                quote = 0;
            }
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == wanted) {
            return i;
        }
    }
    return std::string_view::npos;
}

void SkipSpace(std::string_view text, std::size_t& pos) {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
}

bool ParseValue(std::string_view text, std::size_t& pos, ProfileValue& value, int depth,
                std::string& error);

bool ParseQuoted(std::string_view text, std::size_t& pos, std::string& out, std::string& error) {
    const char quote = text[pos++];
    out.clear();
    while (pos < text.size()) {
        const char c = text[pos++];
        if (c == quote) {
            return true;
        }
        if (quote == '"' && c == '\\') {
            if (pos >= text.size()) {
                return Failure(error, "unterminated string escape");
            }
            const char escaped = text[pos++];
            switch (escaped) {
            case 'n':
                out.push_back('\n');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case '"':
                out.push_back('"');
                break;
            case '\\':
                out.push_back('\\');
                break;
            default:
                return Failure(error, "unknown string escape");
            }
            continue;
        }
        out.push_back(c);
    }
    return Failure(error, "unterminated string");
}

bool ParseArray(std::string_view text, std::size_t& pos, ProfileValue& value, int depth,
                std::string& error) {
    if (depth > MaxValueDepth) {
        return Failure(error, "arrays nest too deeply");
    }
    ++pos; // [
    value = ProfileValue{};
    value.type = ProfileValueType::Array;
    SkipSpace(text, pos);
    if (pos < text.size() && text[pos] == ']') {
        ++pos;
        return true;
    }
    for (;;) {
        ProfileValue item;
        if (!ParseValue(text, pos, item, depth, error)) {
            return false;
        }
        value.array.push_back(std::move(item));
        SkipSpace(text, pos);
        if (pos >= text.size()) {
            return Failure(error, "unterminated array");
        }
        if (text[pos] == ',') {
            ++pos;
            SkipSpace(text, pos);
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
                return true;
            }
            continue;
        }
        if (text[pos] == ']') {
            ++pos;
            return true;
        }
        return Failure(error, "expected ',' or ']'");
    }
}

bool ParseNumber(std::string_view text, std::size_t& pos, ProfileValue& value, std::string& error) {
    const std::size_t start = pos;
    bool negative = false;
    if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) {
        negative = text[pos] == '-';
        ++pos;
    }
    if (pos + 1 < text.size() && text[pos] == '0' && (text[pos + 1] == 'x' || text[pos + 1] == 'X')) {
        pos += 2;
        std::uint64_t result = 0;
        bool any = false;
        while (pos < text.size()) {
            const char c = text[pos];
            if (c == '_') {
                ++pos;
                continue;
            }
            int digit = -1;
            if (c >= '0' && c <= '9') {
                digit = c - '0';
            } else if (c >= 'a' && c <= 'f') {
                digit = c - 'a' + 10;
            } else if (c >= 'A' && c <= 'F') {
                digit = c - 'A' + 10;
            }
            if (digit < 0) {
                break;
            }
            any = true;
            if (result > (UINT64_MAX >> 4)) {
                return Failure(error, "integer overflows 64 bits");
            }
            result = (result << 4) | static_cast<std::uint64_t>(digit);
            ++pos;
        }
        if (!any) {
            return Failure(error, "empty hexadecimal integer");
        }
        value = ProfileValue{};
        value.type = ProfileValueType::Integer;
        value.integer = static_cast<std::int64_t>(negative ? 0 - result : result);
        return true;
    }
    bool is_float = false;
    while (pos < text.size()) {
        const char c = text[pos];
        if (std::isdigit(static_cast<unsigned char>(c)) || c == '_') {
            ++pos;
            continue;
        }
        if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
            is_float = is_float || c == '.' || c == 'e' || c == 'E';
            ++pos;
            continue;
        }
        break;
    }
    std::string token(text.substr(start, pos - start));
    token.erase(std::remove(token.begin(), token.end(), '_'), token.end());
    if (token.empty() || token == "+" || token == "-") {
        return Failure(error, "expected a value");
    }
    value = ProfileValue{};
    if (is_float) {
        char* end = nullptr;
        errno = 0;
        value.number = std::strtod(token.c_str(), &end);
        if (end == token.c_str() || *end != '\0' || errno == ERANGE) {
            return Failure(error, "bad floating-point number");
        }
        value.type = ProfileValueType::Float;
        return true;
    }
    char* end = nullptr;
    errno = 0;
    const long long number = std::strtoll(token.c_str(), &end, 10);
    if (end == token.c_str() || *end != '\0' || errno == ERANGE) {
        return Failure(error, "bad integer");
    }
    value.type = ProfileValueType::Integer;
    value.integer = number;
    return true;
}

bool ParseValue(std::string_view text, std::size_t& pos, ProfileValue& value, int depth,
                std::string& error) {
    SkipSpace(text, pos);
    if (pos >= text.size()) {
        return Failure(error, "missing value");
    }
    const char c = text[pos];
    if (c == '"' || c == '\'') {
        value = ProfileValue{};
        value.type = ProfileValueType::String;
        return ParseQuoted(text, pos, value.text, error);
    }
    if (c == '[') {
        return ParseArray(text, pos, value, depth + 1, error);
    }
    if (text.compare(pos, 4, "true") == 0) {
        pos += 4;
        value = ProfileValue{};
        value.type = ProfileValueType::Boolean;
        value.boolean = true;
        return true;
    }
    if (text.compare(pos, 5, "false") == 0) {
        pos += 5;
        value = ProfileValue{};
        value.type = ProfileValueType::Boolean;
        value.boolean = false;
        return true;
    }
    return ParseNumber(text, pos, value, error);
}

bool AddField(ProfileValue& table, std::string key, ProfileValue value, std::string& error) {
    for (const auto& field : table.table) {
        if (field.first == key) {
            return Failure(error, "duplicate key '" + key + "'");
        }
    }
    table.table.emplace_back(std::move(key), std::move(value));
    return true;
}

std::string ParseKey(std::string_view text, std::string& error) {
    const std::string key = Trim(text);
    if (key.empty()) {
        Failure(error, "missing key");
        return {};
    }
    if (key.front() == '"' || key.front() == '\'') {
        std::size_t pos = 0;
        std::string out;
        if (!ParseQuoted(key, pos, out, error)) {
            return {};
        }
        SkipSpace(key, pos);
        if (pos != key.size()) {
            Failure(error, "text after a quoted key");
            return {};
        }
        return out;
    }
    for (const char c : key) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') {
            Failure(error, "bad key '" + key + "'");
            return {};
        }
    }
    return key;
}

std::vector<std::string> TablePath(std::string_view header, std::string& error) {
    std::string text = Trim(header);
    if (text.size() < 2 || text.front() != '[' || text.back() != ']') {
        Failure(error, "bad table header");
        return {};
    }
    if (text.size() > 2 && text[0] == '[' && text[1] == '[') {
        Failure(error, "array tables ([[...]]) are not part of a profile");
        return {};
    }
    text = text.substr(1, text.size() - 2);
    std::vector<std::string> path;
    std::string part;
    for (std::size_t i = 0; i <= text.size(); ++i) {
        if (i == text.size() || text[i] == '.') {
            const std::string key = ParseKey(part, error);
            if (key.empty()) {
                return {};
            }
            path.push_back(key);
            if (path.size() > MaxTableDepth) {
                Failure(error, "table headers nest too deeply");
                return {};
            }
            part.clear();
        } else {
            part.push_back(text[i]);
        }
    }
    return path;
}

ProfileValue* EnsureTable(ProfileValue& root, const std::vector<std::string>& path,
                          std::string& error) {
    ProfileValue* table = &root;
    for (const std::string& key : path) {
        if (table->type != ProfileValueType::Table) {
            Failure(error, "'" + key + "' is not a table");
            return nullptr;
        }
        ProfileValue* next = nullptr;
        for (auto& field : table->table) {
            if (field.first == key) {
                next = &field.second;
                break;
            }
        }
        if (next == nullptr) {
            table->table.emplace_back(key, Table());
            next = &table->table.back().second;
        } else if (next->type != ProfileValueType::Table) {
            Failure(error, "'" + key + "' is not a table");
            return nullptr;
        }
        table = next;
    }
    return table;
}

struct Line {
    std::size_t number = 0;
    std::string text;
};

bool ParseDocument(std::string_view text, ProfileValue& root, std::string& error) {
    root = Table();
    ProfileValue* current = &root;
    std::vector<Line> lines;
    std::size_t number = 1;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t end = text.find('\n', start);
        const std::string_view piece =
            end == std::string_view::npos ? text.substr(start) : text.substr(start, end - start);
        lines.push_back({number, std::string(piece)});
        if (end == std::string_view::npos) {
            break;
        }
        start = end + 1;
        ++number;
    }
    for (std::size_t i = 0; i < lines.size(); ++i) {
        std::string line = StripComment(lines[i].text);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        line = Trim(line);
        if (line.empty()) {
            continue;
        }
        std::string line_error;
        if (line.front() == '[') {
            const std::vector<std::string> path = TablePath(line, line_error);
            if (path.empty()) {
                return Failure(error, "line " + std::to_string(lines[i].number) + ": " + line_error);
            }
            current = EnsureTable(root, path, line_error);
            if (current == nullptr) {
                return Failure(error, "line " + std::to_string(lines[i].number) + ": " + line_error);
            }
            continue;
        }
        const std::size_t equals = FindOutsideQuotes(line, '=');
        if (equals == std::string::npos) {
            return Failure(error, "line " + std::to_string(lines[i].number) + ": expected key = value");
        }
        const std::string key = ParseKey(std::string_view(line).substr(0, equals), line_error);
        if (key.empty()) {
            return Failure(error, "line " + std::to_string(lines[i].number) + ": " + line_error);
        }
        std::string value_text = Trim(std::string_view(line).substr(equals + 1));
        while (!value_text.empty() && value_text.front() == '[' && !BracketsClosed(value_text) &&
               i + 1 < lines.size()) {
            ++i;
            value_text += ' ';
            value_text += StripComment(lines[i].text);
        }
        ProfileValue value;
        std::size_t pos = 0;
        if (!ParseValue(value_text, pos, value, 0, line_error)) {
            return Failure(error, "line " + std::to_string(lines[i].number) + ": " + line_error);
        }
        SkipSpace(value_text, pos);
        if (pos != value_text.size()) {
            return Failure(error, "line " + std::to_string(lines[i].number) + ": text after the value");
        }
        if (!AddField(*current, key, std::move(value), line_error)) {
            return Failure(error, "line " + std::to_string(lines[i].number) + ": " + line_error);
        }
    }
    return true;
}

bool ReadFile(const std::filesystem::path& path, std::string& text, std::string& error) {
    std::error_code code;
    const auto size = std::filesystem::file_size(path, code);
    if (code || size > MaxProfileBytes) {
        return Failure(error, code ? "cannot read " + path.string()
                                   : path.string() + " is larger than 1 MiB");
    }
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        return Failure(error, "cannot open " + path.string());
    }
    text.assign(std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{});
    if (!file.good() && !file.eof()) {
        return Failure(error, "cannot read " + path.string());
    }
    return true;
}

const ProfileValue* Field(const ProfileValue& table, std::string_view name) {
    if (table.type != ProfileValueType::Table) {
        return nullptr;
    }
    for (const auto& field : table.table) {
        if (field.first == name) {
            return &field.second;
        }
    }
    return nullptr;
}

bool SerialMatches(const ProfileValue& root, std::string_view serial) {
    const ProfileValue* profile = Field(root, "profile");
    if (profile == nullptr) {
        return false;
    }
    if (const ProfileValue* one = Field(*profile, "serial");
        one != nullptr && one->type == ProfileValueType::String && one->text == serial) {
        return true;
    }
    const ProfileValue* serials = Field(*profile, "serials");
    if (serials == nullptr || serials->type != ProfileValueType::Array) {
        return false;
    }
    for (const ProfileValue& item : serials->array) {
        if (item.type == ProfileValueType::String && item.text == serial) {
            return true;
        }
    }
    return false;
}

std::string DeclaredName(const ProfileValue& root) {
    const ProfileValue* profile = Field(root, "profile");
    const ProfileValue* name = profile ? Field(*profile, "name") : nullptr;
    return name != nullptr && name->type == ProfileValueType::String ? name->text : std::string{};
}

std::string Slug(std::string_view name) {
    std::string out;
    bool dash = false;
    for (const char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            dash = false;
        } else if (!out.empty() && !dash) {
            out.push_back('-');
            dash = true;
        }
    }
    while (!out.empty() && out.back() == '-') {
        out.pop_back();
    }
    return out;
}

std::string Lower(std::string text) {
    for (char& c : text) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return text;
}

/// The profiles folders, the higher priority first: an explicit folder; the player's data and
/// user folders (a profile can be added or fixed without a new build); the working folder (the
/// checkout, or the package root run.sh starts in).
std::vector<std::filesystem::path> SearchFolders() {
    std::vector<std::filesystem::path> folders;
    const auto add = [&](const std::filesystem::path& path) {
        if (path.empty()) {
            return;
        }
        std::error_code code;
        const std::filesystem::path canonical = std::filesystem::weakly_canonical(path, code);
        const std::filesystem::path value = code ? path : canonical;
        if (std::find(folders.begin(), folders.end(), value) == folders.end()) {
            folders.push_back(value);
        }
    };
    if (const char* explicit_dir = bb_env("BB_GAME_PROFILES_DIR");
        explicit_dir != nullptr && explicit_dir[0] != '\0') {
        add(explicit_dir);
        return folders;
    }
    if (const char* data = bb_env("BB_DATA_DIR"); data != nullptr && data[0] != '\0') {
        add(std::filesystem::path(data) / "profiles");
    }
    if (const char* user = bb_env("BB_GPU_USER_DIR"); user != nullptr && user[0] != '\0') {
        add(std::filesystem::path(user) / "profiles");
    }
    std::error_code code;
    const std::filesystem::path cwd = std::filesystem::current_path(code);
    if (!code) {
        add(cwd / "profiles");
    }
    return folders;
}

bool LoadFile(const std::filesystem::path& path, ProfileValue& root, std::string& error) {
    std::string text;
    if (!ReadFile(path, text, error)) {
        return false;
    }
    return ParseDocument(text, root, error);
}

/// The first knowledge file of one folder for `serial` / `profile_name`: the exact
/// <serial>.toml, else one whose [profile] names the serial, else <slug of the name>.toml.
bool LoadFromFolder(const std::filesystem::path& folder, const char* serial, const char* name,
                    KnowledgeFile& found) {
    std::error_code code;
    if (folder.empty() || !std::filesystem::is_directory(folder, code) || code) {
        return false;
    }
    std::vector<std::filesystem::path> files;
    try {
        for (const auto& entry : std::filesystem::directory_iterator{folder, code}) {
            if (code) {
                return false;
            }
            if (!entry.is_regular_file(code) || code) {
                code.clear();
                continue;
            }
            if (Lower(entry.path().extension().string()) == ".toml") {
                files.push_back(entry.path());
            }
        }
    } catch (const std::exception&) {
        // The listing is only a convenience; a bad folder must not throw into bbgpu_init.
        return false;
    }
    std::sort(files.begin(), files.end());
    struct Parsed {
        std::filesystem::path path;
        ProfileValue root;
    };
    std::vector<Parsed> parsed;
    for (const std::filesystem::path& path : files) {
        Parsed item;
        std::string error;
        if (!LoadFile(path, item.root, error)) {
            std::printf("Game profile: %s: %s\n", path.string().c_str(), error.c_str());
            continue;
        }
        item.path = path;
        parsed.push_back(std::move(item));
    }
    const auto accept = [&](const Parsed& item) {
        found.loaded = true;
        found.path = item.path.string();
        found.root = item.root;
    };
    if (serial != nullptr && serial[0] != '\0') {
        const std::string exact = std::string(serial) + ".toml";
        for (const Parsed& item : parsed) {
            if (Lower(item.path.filename().string()) == Lower(exact)) {
                accept(item);
                return true;
            }
        }
        for (const Parsed& item : parsed) {
            if (SerialMatches(item.root, serial)) {
                accept(item);
                return true;
            }
        }
    }
    if (name != nullptr && name[0] != '\0') {
        const std::string wanted = Slug(name) + ".toml";
        for (const Parsed& item : parsed) {
            if (Lower(item.path.filename().string()) == wanted ||
                Lower(Slug(DeclaredName(item.root))) + ".toml" == wanted) {
                accept(item);
                return true;
            }
        }
    }
    return false;
}

bool ParseHash(const ProfileValue& value, std::uint64_t& hash) {
    if (value.type == ProfileValueType::Integer) {
        hash = static_cast<std::uint64_t>(value.integer);
        return hash != 0;
    }
    if (value.type != ProfileValueType::String || value.text.empty()) {
        return false;
    }
    const char* text = value.text.c_str();
    if (text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        text += 2;
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long number = std::strtoull(text, &end, 16);
    if (end == text || *end != '\0' || errno == ERANGE || number == 0) {
        return false;
    }
    hash = number;
    return true;
}

bool ReadHash(std::string_view key, std::uint64_t& hash) {
    const ProfileValue* value = Lookup(key);
    return value != nullptr && ParseHash(*value, hash);
}

} // namespace

const ProfileValue* ProfileValue::Field(std::string_view name) const {
    return Game::Field(*this, name);
}

const ProfileValue* Lookup(std::string_view key) {
    if (!knowledge.loaded) {
        return nullptr;
    }
    const ProfileValue* value = &knowledge.root;
    std::size_t start = 0;
    while (start <= key.size()) {
        const std::size_t dot = key.find('.', start);
        const std::string_view part =
            dot == std::string_view::npos ? key.substr(start) : key.substr(start, dot - start);
        value = value->Field(part);
        if (value == nullptr || dot == std::string_view::npos) {
            break;
        }
        start = dot + 1;
    }
    return value != nullptr && !Empty(*value) ? value : nullptr;
}

bool ResolveShaderAlias(std::string_view name, std::string_view stage, std::uint64_t& hash) {
    std::string shader(name);
    std::string shader_stage(stage);
    if (shader_stage.empty()) {
        const std::size_t dot = shader.rfind('.');
        if (dot != std::string::npos) {
            shader_stage = shader.substr(dot + 1);
            shader.resize(dot);
        }
    }
    if (shader.empty()) {
        return false;
    }
    if (shader_stage == "vs" || shader_stage == "ps") {
        if (ReadHash("render." + shader + "_" + shader_stage, hash)) {
            return true;
        }
    }
    // A profile may also name the program without its stage (render.grass), and a mod may spell
    // the stage in the name itself (@grass_vs.vs.inject.glsl).
    return ReadHash("render." + shader, hash);
}

void ResetKnowledge() {
    knowledge = KnowledgeFile{};
}

void LoadKnowledge(const char* serial, const char* profile_name) {
    ResetKnowledge();
    if (bb_env_off("BB_GAME_PROFILES")) {
        std::printf("Game profiles: off (BB_GAME_PROFILES=0)\n");
        return;
    }
    for (const std::filesystem::path& folder : SearchFolders()) {
        KnowledgeFile found;
        if (!LoadFromFolder(folder, serial, profile_name, found)) {
            continue;
        }
        const std::string name = DeclaredName(found.root);
        const std::string where =
            serial != nullptr && serial[0] != '\0'
                ? std::string(" (") + serial + ")"
                : std::string{};
        std::printf("Game profiles: %s%s from %s\n", name.empty() ? "?" : name.c_str(),
                    where.c_str(), found.path.c_str());
        knowledge = std::move(found);
        return;
    }
    if (profile_name != nullptr && profile_name[0] != '\0') {
        std::printf("Game profiles: no knowledge file for %s%s%s (profiles/<game>.toml)\n",
                    profile_name, serial && serial[0] ? ", " : "", serial && serial[0] ? serial : "");
    }
}

bool LoadKnowledgeForTest(const char* folder, const char* serial, const char* profile_name) {
    ResetKnowledge();
    if (folder == nullptr || folder[0] == '\0') {
        return false;
    }
    KnowledgeFile found;
    if (!LoadFromFolder(folder, serial, profile_name, found)) {
        return false;
    }
    knowledge = std::move(found);
    return true;
}

} // namespace Game
