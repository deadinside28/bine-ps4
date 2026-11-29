-- bine mods SDK example (docs/MODDING.md): hook a function of the game by a name from its
-- profile, count the calls, and print the count every five seconds. `args` holds the first six
-- integer arguments of the game function (read-only); the function itself runs unchanged after
-- this callback returns.

local calls = 0
local last = now_ms()

local function on_analog_getter(args)
    calls = calls + 1
    local now = now_ms()
    if now - last >= 5000 then
        log("analog_getter calls in", now - last, "ms:", calls)
        calls = 0
        last = now
    end
end

-- The bloodborne profile's name (gpu/games/bloodborne.cpp). A byte signature works too:
-- hook("C5 F8 57 C0 83 FE ?? 77 ?? 48 63 C6 C5 FA 10 84 87 E4 01 00 00 C3", on_analog_getter)
hook("bloodborne.analog_getter", on_analog_getter)
