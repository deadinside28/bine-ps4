// SPDX-FileCopyrightText: Copyright 2026 bine contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// macOS: <ucontext.h> refuses to compile without _XOPEN_SOURCE (its makecontext family is
// deprecated); the signal handlers only need ucontext_t, which <signal.h> has. On the include path
// first on Apple, as gpu/platform/win32/include/ucontext.h is on Windows.
#pragma once
#include <signal.h>
#include <sys/ucontext.h>
