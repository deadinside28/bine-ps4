-- bine Step 2 example (docs/mods/lua.md): feed the injection's live params from the scene camera.
-- `@grass.vs.inject.glsl` reads params[0] as the live trample centre (x, y, z, radius) and
-- params[1..3] as the last steps (x, y, z, weight). Every frame the script moves the centre in
-- front of the camera and keeps a short, fading trail behind it, so pressed grass stands up again
-- a few seconds after the player walks on.
require_api(2)

local RADIUS = 1.6  -- trample radius, in the game's model/world units
local LOOK = 2.5    -- how far in front of the camera the trample centre sits (metres)
local STEP = 0.6    -- distance between two recorded trail points
local FADE = 4.0    -- seconds for a trail point to lose its weight
local MAX_STEPS = 3 -- params[1..3]

-- The trail is a ring buffer of {x, z, age}. Only a recorded step allocates; the per-frame path
-- touches the atomics in C and does no table work beyond the age loop.
local trail = {}
local last_ms = now_ms()

local function on_frame()
    local x, y, z = bine.camera_position()
    if not x then
        return -- no scene camera yet (a menu, a 2D game): keep the manifest's params
    end
    local fx, fy, fz = bine.camera_forward()
    if not fx then
        return
    end

    local now = now_ms()
    local dt = math.min((now - last_ms) / 1000.0, 0.25)
    last_ms = now

    -- The ground focus in front of the camera; the shader ignores its y and uses XZ only.
    local cx = x + fx * LOOK
    local cz = z + fz * LOOK

    for i = #trail, 1, -1 do
        local point = trail[i]
        point.age = point.age + dt
        if point.age >= FADE then
            table.remove(trail, i)
        end
    end

    local head = trail[1]
    local moved = not head
    if head then
        local dx, dz = cx - head.x, cz - head.z
        moved = dx * dx + dz * dz >= STEP * STEP
    end
    if moved then
        table.insert(trail, 1, {x = cx, z = cz, age = 0.0})
        while #trail > MAX_STEPS do
            table.remove(trail)
        end
    end

    bine.set_inject_param(0, cx, 0.0, cz, RADIUS)
    for i = 1, MAX_STEPS do
        local point = trail[i]
        if point then
            bine.set_inject_param(i, point.x, 0.0, point.z, 1.0 - point.age / FADE)
        else
            -- A zero weight is an empty slot; the shader still reads the point but adds nothing.
            bine.set_inject_param(i, 0.0, 0.0, 0.0, 0.0)
        end
    end
end

-- A per-frame game function a profile names: Bloodborne's pad analog getter runs every frame.
-- Without it (another game, profiles disabled) the mod still loads and keeps the fallback params.
local target = profile.get("logic.analog_getter")
if target then
    hook(target, on_frame)
end
