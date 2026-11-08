// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* Script patches: the HKS lexer/block parser, merging by function name, conflicts and cache. */
#define _GNU_SOURCE
#include "../src/runtime_mods.h"
#include <assert.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void make_dirs(char *path) {
    for (char *p = path + 1; *p; ++p) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(path, 0755);
        *p = '/';
    }
    mkdir(path, 0755);
}

static void write_file(const char *path, const char *text) {
    char copy[1024];
    snprintf(copy, sizeof(copy), "%s", path);
    char *slash = strrchr(copy, '/');
    if (slash) { *slash = 0; make_dirs(copy); }
    FILE *f = fopen(path, "w");
    assert(f);
    assert(fputs(text, f) >= 0);
    assert(!fclose(f));
}

static void remove_tree(const char *path) {
    DIR *d = opendir(path);
    if (!d) { unlink(path); return; }
    for (struct dirent *e; (e = readdir(d));) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char child[1024];
        snprintf(child, sizeof(child), "%s/%s", path, e->d_name);
        struct stat s;
        if (!lstat(child, &s) && S_ISDIR(s.st_mode)) remove_tree(child);
        else unlink(child);
    }
    closedir(d);
    rmdir(path);
}

static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    assert(f);
    assert(!fseek(f, 0, SEEK_END));
    long size = ftell(f);
    assert(size >= 0);
    rewind(f);
    char *text = calloc((size_t)size + 1, 1);
    assert(text);
    assert(fread(text, 1, (size_t)size, f) == (size_t)size);
    fclose(f);
    return text;
}

static void mod(const char *root, const char *folder, const char *manifest) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s/mod.toml", root, folder);
    write_file(path, manifest);
}

static const char base_text[] =
    "-- header comment: \"end\" is not a block here\n"
    "Header = 1\n"
    "\n"
    "function A()\n"
    "    local text = \"end of A\"\n"
    "    if Header == 1 then\n"
    "        return 1\n"
    "    end\n"
    "    return 0\n"
    "end\n"
    "\n"
    "function B()\n"
    "    local n = 0\n"
    "    for i = 1, 2 do\n"
    "        while n < 3 do\n"
    "            n = n + 1\n"
    "        end\n"
    "    end\n"
    "    repeat\n"
    "        n = n - 1\n"
    "    until n == 0\n"
    "    --[[ block comment with end\n"
    "    ]]\n"
    "    return n\n"
    "end\n"
    "\n"
    "function Dup()\n"
    "    return 1\n"
    "end\n"
    "\n"
    "function Dup()\n"
    "    return 2\n"
    "end\n"
    "\n"
    "TopLevel = 7\n";

static const char override_one[] =
    "-- replaces A and adds NewOne\n"
    "function A()\n"
    "    local text = \"-- not a comment; end\"\n"
    "    return 10\n"
    "end\n"
    "\n"
    "function NewOne()\n"
    "    return 11\n"
    "end\n";

static const char override_two[] =
    "function A()\n"
    "    return 20\n"
    "end\n"
    "\n"
    "function NewOne()\n"
    "    return 21\n"
    "end\n"
    "\n"
    "function Dup()\n"
    "    return 3\n"
    "end\n";

static char *translated(const char *guest) {
    static char out[1024];
    out[0] = 0;
    return runtime_mods_translate(guest, out, sizeof(out)) ? out : NULL;
}

static int conflicts_named(const char *function, const char *winner) {
    int found = 0;
    for (int i = 0; i < runtime_mods_conflict_count(); ++i) {
        char path[512], loser[256], won[256];
        assert(runtime_mods_conflict(i, path, sizeof(path), loser, sizeof(loser), won,
                                      sizeof(won)));
        if (strstr(path, function) && !strcmp(won, winner)) ++found;
    }
    return found;
}

static void test_merge(const char *root) {
    char user[1024], mods[1024], path[2048];
    snprintf(user, sizeof(user), "%s/user", root);
    make_dirs(user);
    snprintf(mods, sizeof(mods), "%s/mods", root);
    assert(setenv("BB_MODS_DIR", mods, 1) == 0);
    unsetenv("BB_MODS_ENABLED");
    unsetenv("BB_MOD_SCRIPTS");
    unsetenv("BB_MOD_CACHE_DIR");

    mod(mods, "Base", "name = \"Base\"\n");
    snprintf(path, sizeof(path), "%s/Base/dvdroot_ps4/action/script/c0000.hks", mods);
    write_file(path, base_text);
    mod(mods, "One", "name = \"One\"\npriority = 10\n");
    snprintf(path, sizeof(path), "%s/One/dvdroot_ps4/action/script/c0000.hks.override", mods);
    write_file(path, override_one);
    mod(mods, "Two", "name = \"Two\"\npriority = 20\n");
    snprintf(path, sizeof(path), "%s/Two/dvdroot_ps4/action/script/c0000.hks.patch.hks", mods);
    write_file(path, override_two);

    assert(runtime_mods_script_patch_count() == 0);
    assert(runtime_mods_configure(user, "CUSA03173") == 3);
    assert(runtime_mods_script_patch_count() == 2);
    char *merged = translated("/app0/dvdroot_ps4/action/script/c0000.hks");
    assert(merged);
    assert(strstr(merged, "/modcache/"));
    char *text = read_text(merged);
    assert(strstr(text, "return 20\n"));   /* Two wins A */
    assert(!strstr(text, "return 10\n"));  /* the losing override is not in the file */
    assert(strstr(text, "return 21\n"));   /* Two wins the new function */
    assert(!strstr(text, "return 11\n"));
    assert(strstr(text, "return 1\n"));    /* the first base Dup stays */
    assert(strstr(text, "return 3\n"));    /* the last base Dup is replaced */
    assert(!strstr(text, "return 2\n"));
    assert(strstr(text, "until n == 0")); /* B with its nested blocks survives */
    assert(strstr(text, "function NewOne"));
    assert(conflicts_named("(function A)", "Two") == 1);
    assert(conflicts_named("(function NewOne)", "Two") == 1);
    free(text);

    /* A second start builds the same content-addressed cache file. */
    assert(runtime_mods_configure(user, "CUSA03173") == 3);
    char second[2048];
    assert(runtime_mods_translate("/app0/dvdroot_ps4/action/script/c0000.hks", second,
                                  sizeof(second)));
    assert(!strcmp(second, merged));

    /* Editing an override makes a new cache entry with the new text. */
    snprintf(path, sizeof(path), "%s/Two/dvdroot_ps4/action/script/c0000.hks.patch.hks", mods);
    write_file(path, "function A()\n    return 30\nend\n");
    assert(runtime_mods_configure(user, "CUSA03173") == 3);
    char third[2048];
    assert(runtime_mods_translate("/app0/dvdroot_ps4/action/script/c0000.hks", third,
                                  sizeof(third)));
    assert(strcmp(third, second));
    char *changed = read_text(third);
    assert(strstr(changed, "return 30\n"));
    free(changed);
    remove_tree(root);
}

static void test_missing_base(const char *root) {
    char user[1024], mods[1024], path[2048];
    snprintf(user, sizeof(user), "%s/user", root);
    make_dirs(user);
    snprintf(mods, sizeof(mods), "%s/mods", root);
    assert(setenv("BB_MODS_DIR", mods, 1) == 0);
    mod(mods, "Only", "name = \"Only\"\n");
    snprintf(path, sizeof(path), "%s/Only/dvdroot_ps4/action/script/c0000.hks.override", mods);
    write_file(path, override_one);
    assert(runtime_mods_configure(user, "CUSA03173") == 1);
    assert(!translated("/app0/dvdroot_ps4/action/script/c0000.hks"));
    remove_tree(root);
}

static void test_binary_base(const char *root) {
    char user[1024], mods[1024], path[2048];
    snprintf(user, sizeof(user), "%s/user", root);
    make_dirs(user);
    snprintf(mods, sizeof(mods), "%s/mods", root);
    assert(setenv("BB_MODS_DIR", mods, 1) == 0);
    mod(mods, "Compiled", "name = \"Compiled\"\n");
    snprintf(path, sizeof(path), "%s/Compiled/dvdroot_ps4/action/script/c0000.hks", mods);
    {
        char copy[2048];
        snprintf(copy, sizeof(copy), "%s", path);
        char *slash = strrchr(copy, '/');
        assert(slash);
        *slash = 0;
        make_dirs(copy);
        FILE *f = fopen(path, "wb");
        assert(f);
        const unsigned char bytes[] = {0x1b, 0x4c, 0x75, 0x61, 0x51, 0, 0, 0};
        assert(fwrite(bytes, 1, sizeof(bytes), f) == sizeof(bytes));
        assert(!fclose(f));
    }
    mod(mods, "Patch", "name = \"Patch\"\npriority = 10\n");
    snprintf(path, sizeof(path), "%s/Patch/dvdroot_ps4/action/script/c0000.hks.override", mods);
    write_file(path, override_one);
    assert(runtime_mods_configure(user, "CUSA03173") == 2);
    char *file = translated("/app0/dvdroot_ps4/action/script/c0000.hks");
    assert(file);
    assert(!strstr(file, "/modcache/")); /* the compiled base is left alone */
    remove_tree(root);
}

static void test_broken_override(const char *root) {
    char user[1024], mods[1024], path[2048];
    snprintf(user, sizeof(user), "%s/user", root);
    make_dirs(user);
    snprintf(mods, sizeof(mods), "%s/mods", root);
    assert(setenv("BB_MODS_DIR", mods, 1) == 0);
    mod(mods, "Base", "name = \"Base\"\n");
    snprintf(path, sizeof(path), "%s/Base/dvdroot_ps4/action/script/c0000.hks", mods);
    write_file(path, base_text);
    mod(mods, "Broken", "name = \"Broken\"\npriority = 10\n");
    snprintf(path, sizeof(path), "%s/Broken/dvdroot_ps4/action/script/c0000.hks.override", mods);
    write_file(path, "function Broken()\n    if true then\n        return 1\n");
    mod(mods, "Good", "name = \"Good\"\npriority = 20\n");
    snprintf(path, sizeof(path), "%s/Good/dvdroot_ps4/action/script/c0000.hks.override", mods);
    write_file(path, "function A()\n    return 99\nend\n");
    assert(runtime_mods_configure(user, "CUSA03173") == 3);
    char *merged = translated("/app0/dvdroot_ps4/action/script/c0000.hks");
    assert(merged);
    char *text = read_text(merged);
    assert(strstr(text, "return 99\n")); /* the broken file does not stop the good one */
    free(text);
    remove_tree(root);
}

static void test_anonymous(const char *root) {
    char user[1024], mods[1024], path[2048];
    snprintf(user, sizeof(user), "%s/user", root);
    make_dirs(user);
    snprintf(mods, sizeof(mods), "%s/mods", root);
    assert(setenv("BB_MODS_DIR", mods, 1) == 0);
    mod(mods, "Base", "name = \"Base\"\n");
    snprintf(path, sizeof(path), "%s/Base/dvdroot_ps4/action/script/c0000.hks", mods);
    write_file(path,
               "local callback = function(x)\n"
               "    return x\n"
               "end\n"
               "\n"
               "function A()\n"
               "    local inner = function(y)\n"
               "        if y then return 1 end\n"
               "        return 0\n"
               "    end\n"
               "    return inner(1)\n"
               "end\n");
    mod(mods, "Hooks", "name = \"Hooks\"\npriority = 10\n");
    snprintf(path, sizeof(path), "%s/Hooks/dvdroot_ps4/action/script/c0000.hks.override", mods);
    write_file(path,
               "function A()\n"
               "    local f = function()\n"
               "        return 5\n"
               "    end\n"
               "    return f()\n"
               "end\n");
    assert(runtime_mods_configure(user, "CUSA03173") == 2);
    char *merged = translated("/app0/dvdroot_ps4/action/script/c0000.hks");
    assert(merged && strstr(merged, "/modcache/"));
    char *text = read_text(merged);
    assert(strstr(text, "local callback = function(x)")); /* untouched base */
    assert(strstr(text, "return f()"));                  /* the override is in */
    assert(!strstr(text, "return inner(1)"));
    free(text);
    remove_tree(root);
}

static void test_empty_base(const char *root) {
    char user[1024], mods[1024], path[2048];
    snprintf(user, sizeof(user), "%s/user", root);
    make_dirs(user);
    snprintf(mods, sizeof(mods), "%s/mods", root);
    assert(setenv("BB_MODS_DIR", mods, 1) == 0);
    mod(mods, "Empty", "name = \"Empty\"\n");
    snprintf(path, sizeof(path), "%s/Empty/dvdroot_ps4/action/script/c0000.hks", mods);
    write_file(path, "");
    mod(mods, "Hooks", "name = \"Hooks\"\npriority = 10\n");
    snprintf(path, sizeof(path), "%s/Hooks/dvdroot_ps4/action/script/c0000.hks.override", mods);
    write_file(path, override_one);
    assert(runtime_mods_configure(user, "CUSA03173") == 2);
    char *merged = translated("/app0/dvdroot_ps4/action/script/c0000.hks");
    assert(merged && strstr(merged, "/modcache/"));
    char *text = read_text(merged);
    assert(strstr(text, "function A"));
    assert(strstr(text, "function NewOne"));
    free(text);
    remove_tree(root);
}

static void test_append_before_return(const char *root) {
    char user[1024], mods[1024], path[2048];
    snprintf(user, sizeof(user), "%s/user", root);
    make_dirs(user);
    snprintf(mods, sizeof(mods), "%s/mods", root);
    assert(setenv("BB_MODS_DIR", mods, 1) == 0);
    mod(mods, "Base", "name = \"Base\"\n");
    snprintf(path, sizeof(path), "%s/Base/dvdroot_ps4/action/script/c0000.hks", mods);
    write_file(path, "Header = 1\n\nreturn Header\n");
    mod(mods, "Hooks", "name = \"Hooks\"\npriority = 10\n");
    snprintf(path, sizeof(path), "%s/Hooks/dvdroot_ps4/action/script/c0000.hks.override", mods);
    write_file(path, "function NewOne()\n    return 11\nend\n");
    assert(runtime_mods_configure(user, "CUSA03173") == 2);
    char *merged = translated("/app0/dvdroot_ps4/action/script/c0000.hks");
    assert(merged && strstr(merged, "/modcache/"));
    char *text = read_text(merged);
    char *added = strstr(text, "function NewOne");
    char *ret = strstr(text, "return Header");
    assert(added && ret && added < ret); /* Lua wants the top-level return last */
    free(text);
    remove_tree(root);
}

int main(void) {
    char root[] = "/tmp/bbport-hks-XXXXXX";
    assert(mkdtemp(root));
    test_merge(root);
    test_missing_base(root);
    test_binary_base(root);
    test_broken_override(root);
    test_anonymous(root);
    test_empty_base(root);
    test_append_before_return(root);
    puts("HKS parser, function merge, conflicts and cache PASS");
    return 0;
}
