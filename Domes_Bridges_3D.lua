-- ===========================================================================
--  3D HUB shared core (identical in every 3D Hub tool)
--  maths, periodic noise textures, moods, scene settings, camera, sky model,
--  depth encoding, pixel packing and the optional 1997 retro finish.
-- ===========================================================================
local floor, ceil, sin, cos, sqrt, exp, log, abs, max, min, atan =
  math.floor, math.ceil, math.sin, math.cos, math.sqrt, math.exp, math.log,
  math.abs, math.max, math.min, math.atan
local PI  = math.pi
local TAU = 6.283185307179586
local spack, sunpack, sunp = string.pack, table.unpack, string.unpack
local HUB_VERSION = "1.0"

local function newRng(seed)
  local s = (seed * 0x2545F4914F6CDD1D + 0x1234567)
  return function()
    s = s + 0x9E3779B97F4A7C15
    local z = s
    z = (z ~ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ~ (z >> 27)) * 0x94D049BB133111EB
    z = z ~ (z >> 31)
    return (z >> 11) * (1.0 / 9007199254740992.0)
  end
end
local function clamp(x, a, b) if x < a then return a elseif x > b then return b end return x end
local function smoothstep(a, b, x)
  local t = (x - a) / (b - a)
  if t < 0 then t = 0 elseif t > 1 then t = 1 end
  return t * t * (3 - 2 * t)
end
local function lerp(a, b, t) return a + (b - a) * t end
local function hash2(i, j, s)
  local h = (i * 374761393 + j * 668265263 + s * 1442695041) & 0xFFFFFFFF
  h = ((h ~ (h >> 13)) * 1274126177) & 0xFFFFFFFF
  h = h ~ (h >> 16)
  return (h & 0xFFFFFF) / 16777216.0
end
local function hash3(i, j, k, s)
  return hash2(i + k * 92821, j - k * 68917, s)
end

-- ---------------------------------------------------------------------------
--  Tileable fractal noise textures.  Every texture is periodic over its size,
--  so moving through it by a whole number of texture widths per loop is
--  seamless.  Values are normalised to 0..1.
-- ---------------------------------------------------------------------------
-- one octave of periodic gradient noise on a lattice of LX x LY cells,
-- sampled into an NX x NY grid (added into `acc` with weight w)
local function addOctave(acc, NX, NY, LX, LY, rng, w, ridged)
  local gx, gy = {}, {}
  for j = 0, LY - 1 do
    for i = 0, LX - 1 do
      local a = rng() * TAU
      gx[j * LX + i] = cos(a); gy[j * LX + i] = sin(a)
    end
  end
  local sx, sy = LX / NX, LY / NY
  -- per-column lattice data
  local cI0, cI1, cFx, cU = {}, {}, {}, {}
  for x = 0, NX - 1 do
    local fx = x * sx
    local i0 = floor(fx)
    local t = fx - i0
    cI0[x] = i0 % LX; cI1[x] = (i0 + 1) % LX; cFx[x] = t
    cU[x] = t * t * t * (t * (t * 6 - 15) + 10)
  end
  for y = 0, NY - 1 do
    local fy = y * sy
    local j0 = floor(fy)
    local ty = fy - j0
    local v = ty * ty * ty * (ty * (ty * 6 - 15) + 10)
    local r0 = (j0 % LY) * LX
    local r1 = ((j0 + 1) % LY) * LX
    local base = y * NX
    for x = 0, NX - 1 do
      local tx = cFx[x]
      local i0, i1 = cI0[x], cI1[x]
      local a, b = r0 + i0, r0 + i1
      local c, d = r1 + i0, r1 + i1
      local n00 = gx[a] * tx + gy[a] * ty
      local n10 = gx[b] * (tx - 1) + gy[b] * ty
      local n01 = gx[c] * tx + gy[c] * (ty - 1)
      local n11 = gx[d] * (tx - 1) + gy[d] * (ty - 1)
      local u = cU[x]
      local nx0 = n00 + (n10 - n00) * u
      local nx1 = n01 + (n11 - n01) * u
      local n = nx0 + (nx1 - nx0) * v
      if ridged then n = 0.5 - abs(n) * 1.4 end
      local k = base + x + 1
      acc[k] = acc[k] + n * w
    end
  end
end

-- opt: oct (octaves), base (lattice cells at the first octave), gain, ridged, lac (lacunarity 2)
local function makeFbmTex(NX, NY, seed, opt)
  opt = opt or {}
  local oct, base, gain = opt.oct or 5, opt.base or 4, opt.gain or 0.5
  local rng = newRng(seed * 7919 + 13)
  local acc = {}
  for k = 1, NX * NY do acc[k] = 0 end
  local w, lx, ly = 1, base, max(1, floor(base * NY / NX + 0.5))
  for _ = 1, oct do
    if lx > NX or ly > NY then break end
    addOctave(acc, NX, NY, lx, ly, rng, w, opt.ridged)
    w = w * gain; lx = lx * 2; ly = ly * 2
  end
  local lo, hi = math.huge, -math.huge
  for k = 1, NX * NY do local v = acc[k]; if v < lo then lo = v end; if v > hi then hi = v end end
  local s = 1 / max(1e-9, hi - lo)
  for k = 1, NX * NY do acc[k] = (acc[k] - lo) * s end
  return acc
end

-- wrapped bilinear sample, u,v in texels
local function texSample(T, NX, NY, u, v)
  local iu, iv = floor(u), floor(v)
  local fu, fv = u - iu, v - iv
  local x0 = iu % NX; local x1 = (x0 + 1) % NX
  local y0 = (iv % NY) * NX; local y1 = ((iv + 1) % NY) * NX
  local a, b = T[y0 + x0 + 1], T[y0 + x1 + 1]
  local c, d = T[y1 + x0 + 1], T[y1 + x1 + 1]
  local ab = a + (b - a) * fu
  return ab + (c + (d - c) * fu - ab) * fv
end

-- 1-D periodic smooth noise table (N entries, wraps), values 0..1
local function makeNoise1D(N, seed, oct)
  local T = makeFbmTex(N, 4, seed, { oct = oct or 5, base = 4 })
  local out = {}
  for i = 1, N do out[i] = T[i] end
  local lo, hi = math.huge, -math.huge
  for i = 1, N do lo = min(lo, out[i]); hi = max(hi, out[i]) end
  for i = 1, N do out[i] = (out[i] - lo) / max(1e-9, hi - lo) end
  return out
end
local function n1Sample(T, N, u)
  local i = floor(u); local f = u - i
  local a = T[i % N + 1]; local b = T[(i + 1) % N + 1]
  return a + (b - a) * f
end

-- ---------------------------------------------------------------------------
--  Moods: one shared palette + lighting model so layers from different tools
--  match.  Colours are 0..1 floats.
-- ---------------------------------------------------------------------------
local MOODS = {
  { id = "stormy", name = "Stormy Gold",
    sky = { { 0.00, 1.00, 0.72, 0.38 }, { 0.07, 0.90, 0.52, 0.30 }, { 0.18, 0.54, 0.36, 0.34 },
            { 0.38, 0.26, 0.25, 0.34 }, { 0.70, 0.12, 0.14, 0.24 }, { 1.00, 0.05, 0.07, 0.14 } },
    ground = { 0.10, 0.09, 0.09 }, sunCol = { 1.00, 0.86, 0.55 }, sunGlow = { 1.00, 0.62, 0.22 },
    sunSize = 0.030, glowK = 0.55, light = { 1.00, 0.80, 0.52 }, amb = { 0.30, 0.31, 0.38 },
    haze = { 0.80, 0.60, 0.42 }, hazeDist = 240, cloudLit = { 1.00, 0.80, 0.48 },
    cloudDark = { 0.17, 0.17, 0.22 }, cloudMid = { 0.42, 0.38, 0.40 }, water = { 0.05, 0.10, 0.12 },
    glowA = { 1.00, 0.72, 0.30 }, glowB = { 1.00, 0.92, 0.70 }, stars = 0.0, twin = false,
    sun2Col = { 1.00, 0.70, 0.55 } },
  { id = "dream", name = "Dreamlike Twin Suns",
    sky = { { 0.00, 1.00, 0.82, 0.68 }, { 0.07, 0.98, 0.62, 0.66 }, { 0.20, 0.80, 0.46, 0.76 },
            { 0.42, 0.46, 0.30, 0.70 }, { 0.72, 0.20, 0.15, 0.48 }, { 1.00, 0.07, 0.05, 0.24 } },
    ground = { 0.10, 0.07, 0.14 }, sunCol = { 1.00, 0.95, 0.80 }, sunGlow = { 1.00, 0.66, 0.66 },
    sunSize = 0.034, glowK = 0.60, light = { 1.00, 0.86, 0.80 }, amb = { 0.44, 0.36, 0.60 },
    haze = { 0.92, 0.70, 0.80 }, hazeDist = 220, cloudLit = { 1.00, 0.84, 0.84 },
    cloudDark = { 0.30, 0.22, 0.42 }, cloudMid = { 0.62, 0.50, 0.70 }, water = { 0.05, 0.08, 0.18 },
    glowA = { 0.45, 0.95, 1.00 }, glowB = { 1.00, 0.60, 0.95 }, stars = 0.35, twin = true,
    sun2Col = { 0.62, 0.92, 1.00 } },
  { id = "dusk", name = "Classic 1997 Dusk",
    sky = { { 0.00, 1.00, 0.88, 0.68 }, { 0.08, 0.99, 0.72, 0.62 }, { 0.22, 0.86, 0.58, 0.66 },
            { 0.45, 0.52, 0.48, 0.74 }, { 0.75, 0.27, 0.33, 0.62 }, { 1.00, 0.13, 0.18, 0.44 } },
    ground = { 0.14, 0.12, 0.14 }, sunCol = { 1.00, 0.93, 0.78 }, sunGlow = { 1.00, 0.70, 0.48 },
    sunSize = 0.032, glowK = 0.45, light = { 1.00, 0.86, 0.70 }, amb = { 0.42, 0.40, 0.56 },
    haze = { 0.95, 0.78, 0.72 }, hazeDist = 260, cloudLit = { 1.00, 0.86, 0.72 },
    cloudDark = { 0.36, 0.30, 0.42 }, cloudMid = { 0.70, 0.56, 0.62 }, water = { 0.06, 0.10, 0.18 },
    glowA = { 1.00, 0.70, 0.55 }, glowB = { 0.70, 0.85, 1.00 }, stars = 0.15, twin = false,
    sun2Col = { 1.00, 0.80, 0.70 } },
  { id = "blue", name = "Bryce Blue Noon",
    sky = { { 0.00, 0.94, 0.95, 0.96 }, { 0.06, 0.80, 0.87, 0.95 }, { 0.20, 0.52, 0.68, 0.91 },
            { 0.45, 0.26, 0.45, 0.82 }, { 0.75, 0.12, 0.27, 0.65 }, { 1.00, 0.05, 0.15, 0.48 } },
    ground = { 0.18, 0.18, 0.17 }, sunCol = { 1.00, 0.99, 0.94 }, sunGlow = { 1.00, 0.95, 0.85 },
    sunSize = 0.026, glowK = 0.35, light = { 1.00, 0.97, 0.90 }, amb = { 0.40, 0.48, 0.62 },
    haze = { 0.86, 0.90, 0.95 }, hazeDist = 300, cloudLit = { 1.00, 1.00, 0.98 },
    cloudDark = { 0.52, 0.58, 0.68 }, cloudMid = { 0.82, 0.85, 0.90 }, water = { 0.03, 0.12, 0.22 },
    glowA = { 0.55, 0.85, 1.00 }, glowB = { 1.00, 1.00, 1.00 }, stars = 0.0, twin = false,
    sun2Col = { 1.00, 0.95, 0.90 } },
  { id = "night", name = "Night Glow",
    sky = { { 0.00, 0.32, 0.36, 0.54 }, { 0.07, 0.19, 0.23, 0.43 }, { 0.20, 0.09, 0.12, 0.30 },
            { 0.45, 0.04, 0.06, 0.19 }, { 0.75, 0.02, 0.03, 0.11 }, { 1.00, 0.01, 0.01, 0.06 } },
    ground = { 0.03, 0.03, 0.05 }, sunCol = { 0.92, 0.95, 1.00 }, sunGlow = { 0.50, 0.62, 0.90 },
    sunSize = 0.030, glowK = 0.30, light = { 0.70, 0.78, 1.00 }, amb = { 0.10, 0.12, 0.22 },
    haze = { 0.22, 0.26, 0.40 }, hazeDist = 260, cloudLit = { 0.80, 0.86, 1.00 },
    cloudDark = { 0.04, 0.05, 0.10 }, cloudMid = { 0.16, 0.18, 0.30 }, water = { 0.01, 0.03, 0.08 },
    glowA = { 0.40, 0.80, 1.00 }, glowB = { 1.00, 0.80, 0.45 }, stars = 1.0, twin = false,
    sun2Col = { 0.80, 0.90, 1.00 }, isNight = true },
}
local MOOD_BY_ID, MOOD_NAMES = {}, {}
for i, m in ipairs(MOODS) do MOOD_BY_ID[m.id] = m; MOOD_NAMES[i] = m.name end
local function moodByName(n)
  for _, m in ipairs(MOODS) do if m.name == n or m.id == n then return m end end
  return MOODS[1]
end

-- ---------------------------------------------------------------------------
--  Scene settings shared through the sprite's user data:  [3dhub k=v;k=v]
-- ---------------------------------------------------------------------------
local SCENE_DEFAULT = { mood = "stormy", hz = 58, sunx = 66, sunel = 9, cam = "still", nf = 128, ms = 50, twin = 0 }
local function sceneParse(str)
  local sc = {}
  for k, v in pairs(SCENE_DEFAULT) do sc[k] = v end
  sc.found = false
  if type(str) == "string" then
    local blk = str:match("%[3dhub ([^%]]*)%]")
    if blk then
      sc.found = true
      for k, v in blk:gmatch("(%w+)=([^;]*)") do
        if SCENE_DEFAULT[k] ~= nil then
          if type(SCENE_DEFAULT[k]) == "number" then sc[k] = tonumber(v) or SCENE_DEFAULT[k] else sc[k] = v end
        end
      end
    end
  end
  return sc
end
local function sceneFormat(sc, old)
  local blk = string.format("[3dhub mood=%s;hz=%d;sunx=%d;sunel=%d;cam=%s;nf=%d;ms=%d;twin=%d]",
    sc.mood, floor(sc.hz + 0.5), floor(sc.sunx + 0.5), floor(sc.sunel + 0.5), sc.cam, sc.nf, sc.ms, sc.twin or 0)
  old = old or ""
  if old:find("%[3dhub [^%]]*%]") then
    return (old:gsub("%[3dhub [^%]]*%]", function() return blk end, 1))
  end
  if old == "" then return blk end
  return old .. " " .. blk
end

-- ---------------------------------------------------------------------------
--  Camera + sun + sky model for a W x H canvas.
-- ---------------------------------------------------------------------------
local CAM_H, PERIOD, DEPTH_K = 3.0, 128.0, 16.0
-- Depth codes are continuous: c = 255 Z / (Z + 16) in [1, 254.996]; 255 = sky / infinitely far.
-- The hidden "3D Depth" layer stores floor(c) in red and green and the fraction (1/256 steps) in blue,
-- so later tools read 16-bit depth (no contour banding in fog or focus over long flat ground).
local function encDepth(Z)
  local d = 255 * Z / (Z + DEPTH_K)
  if d < 1 then d = 1 elseif d > 254.996 then d = 254.996 end
  return d
end
local function decDepth(d)
  if d >= 255 then return 1e9 end
  return DEPTH_K * d / (255 - d)
end

local function makeScene(W, H, sc, nf, seed)
  local S = { W = W, H = H, nf = nf, seed = seed }
  S.f = 0.8 * max(W, H)
  S.cx = W * 0.5
  S.hz = sc.hz / 100 * H
  S.camH = CAM_H
  S.P = PERIOD
  S.scale = min(W, H) / 540          -- effect sizes scale with canvas size
  S.mood = moodByName(sc.mood)
  S.sc = sc
  S.twin = (S.mood.twin or (sc.twin or 0) > 0)
  local function sunDir(sx, elDeg)
    local az = atan((sx - S.cx) / S.f)
    local el = elDeg * PI / 180
    local d = { sin(az) * cos(el), sin(el), cos(az) * cos(el) }
    local s = { d = d, sx = S.cx + S.f * d[1] / d[3], sy = S.hz - S.f * d[2] / d[3], az = az, el = el }
    return s
  end
  S.sun = sunDir(sc.sunx / 100 * W, sc.sunel)
  -- second sun (twin suns): up and to the side of the first, on the side with more room
  local side = (sc.sunx > 50) and -1 or 1
  S.sun2 = sunDir(sc.sunx / 100 * W + side * 0.22 * W, sc.sunel * 0.55 + 7)
  S.sun2.side = side
  -- sky gradient LUT over the elevation parameter u = sqrt(sin(elev)) (expands the horizon band)
  local M = S.mood
  local LN = 1024
  local LR, LG, LB = {}, {}, {}
  for i = 0, LN do
    local u = i / LN
    local st = M.sky
    local k = 1
    while k < #st - 1 and u > st[k + 1][1] do k = k + 1 end
    local a, b = st[k], st[k + 1]
    local t = clamp((u - a[1]) / (b[1] - a[1]), 0, 1)
    t = t * t * (3 - 2 * t)
    LR[i] = a[2] + (b[2] - a[2]) * t
    LG[i] = a[3] + (b[3] - a[3]) * t
    LB[i] = a[4] + (b[4] - a[4]) * t
  end
  S.skyLUT = { LR, LG, LB, LN }
  local sd, sd2 = S.sun.d, S.sun2.d
  local sg, s2c, glowK = M.sunGlow, M.sun2Col, M.glowK
  local twin = S.twin
  -- sky colour (no sun disc) for a view direction (dx, dy, dz) with dy >= 0 normalised
  function S.skyDir(dx, dy, dz, gk)
    local u = dy * 1.5625            -- linear in elevation; u = 1 at ~38 degrees
    if u < 0 then u = 0 elseif u > 1 then u = 1 end
    local li = floor(u * LN)
    if li > LN then li = LN end
    local r, g, b = LR[li], LG[li], LB[li]
    local c = dx * sd[1] + dy * sd[2] + dz * sd[3]
    if c > 1 then c = 1 end
    local hb = 1 - u; hb = hb * hb * hb      -- horizon band weight
    local gl = glowK * (0.55 * exp((c - 1) * 9) + 0.35 * exp((c - 1) * 60) + 0.10 * exp((c - 1) * 700))
    gl = (gl * (0.45 + 0.55 * hb) + hb * 0.10 * glowK * (0.5 + 0.5 * c)) * (gk or 1)
    r = r + sg[1] * gl; g = g + sg[2] * gl; b = b + sg[3] * gl
    if twin then
      local c2 = dx * sd2[1] + dy * sd2[2] + dz * sd2[3]
      if c2 > 1 then c2 = 1 end
      local g2 = glowK * 0.6 * (0.45 * exp((c2 - 1) * 14) + 0.55 * exp((c2 - 1) * 120)) * (gk or 1)
      r = r + s2c[1] * g2; g = g + s2c[2] * g2; b = b + s2c[3] * g2
    end
    return r, g, b
  end
  -- view direction through pixel centre (x, y)
  local f, cx, hz = S.f, S.cx, S.hz
  function S.dirOf(x, y)
    local dx, dy = (x + 0.5 - cx) / f, (hz - y - 0.5) / f
    local il = 1 / sqrt(dx * dx + dy * dy + 1)
    return dx * il, dy * il, il
  end
  function S.skyAt(x, y)
    local dx, dy, dz = S.dirOf(x, y)
    return S.skyDir(dx, dy, dz)
  end
  -- ground-plane distance for a row below the horizon (nil above)
  function S.groundZ(y)
    local dy = y + 0.5 - hz
    if dy <= 0 then return nil end
    return f * CAM_H / dy
  end
  return S
end

-- soft-shoulder tone map LUT: 0..4 linear-ish -> 0..255
local TONE_N = 4096
local TONE = {}
for i = 0, TONE_N do
  local x = i / TONE_N * 4
  local y
  if x < 0.82 then y = x else y = 0.82 + 0.18 * (1 - exp(-(x - 0.82) / 0.18)) end
  TONE[i] = floor(clamp(y, 0, 1) * 255 + 0.5)
end
local TONE_K = TONE_N / 4
local function tone8(x)
  local i = floor(x * TONE_K)
  if i < 0 then return 0 elseif i > TONE_N then return 255 end
  return TONE[i]
end
local function packRGBA(r, g, b, a)    -- floats 0..~4 colour, alpha 0..1
  local ai = floor(a * 255 + 0.5)
  if ai <= 0 then return 0 end
  if ai > 255 then ai = 255 end
  return tone8(r) | (tone8(g) << 8) | (tone8(b) << 16) | (ai << 24)
end

-- ---------------------------------------------------------------------------
--  Pixel buffers: flat tables of 0xAABBGGRR integers <-> Image.bytes strings
-- ---------------------------------------------------------------------------
local function packRows(P, W, H)
  local fmt = "<" .. string.rep("I4", W)
  local strs = {}
  for y = 0, H - 1 do
    local b0 = y * W + 1
    strs[y + 1] = spack(fmt, sunpack(P, b0, b0 + W - 1))
  end
  return table.concat(strs)
end
local function unpackBytes(s, W, H)
  local fmt = "<" .. string.rep("I4", W)
  local P, k = {}, 0
  local pos = 1
  for _ = 1, H do
    local row = { sunp(fmt, s, pos) }
    pos = row[W + 1]
    for x = 1, W do P[k + x] = row[x] end
    k = k + W
  end
  return P
end
-- split packed pixels into float channel tables 0..1 (and alpha)
local INV255 = {}
for i = 0, 255 do INV255[i] = i / 255 end
local function toFloat(P, n)
  local R, G, B, A = {}, {}, {}, {}
  for k = 1, n do
    local v = P[k]
    R[k] = INV255[v & 255]; G[k] = INV255[(v >> 8) & 255]; B[k] = INV255[(v >> 16) & 255]; A[k] = INV255[(v >> 24) & 255]
  end
  return R, G, B, A
end

-- built-in backdrop (used when there is no active sprite): mood sky above the
-- horizon, a calm dark sea mirroring it below.
local function backdrop(S)
  local W, H = S.W, S.H
  local P = {}
  local M = S.mood
  local wr, wg, wb = M.water[1], M.water[2], M.water[3]
  local sunTrailX = S.sun.sx
  for y = 0, H - 1 do
    local row = y * W
    local gz = S.groundZ(y)
    for x = 0, W - 1 do
      local r, g, b
      if not gz then
        r, g, b = S.skyAt(x, y)
      else
        local my = 2 * S.hz - y - 1
        local dx, dy, dz = S.dirOf(x, my)
        r, g, b = S.skyDir(dx, max(0, dy), dz)
        local el = (y + 0.5 - S.hz) / S.f
        local fr = 0.10 + 0.75 * (1 - min(1, el * 3.2)) ^ 4
        local trail = exp(-((x + 0.5 - sunTrailX) / (W * 0.06 + (y - S.hz) * 0.25)) ^ 2) * 0.35 * fr
        r = wr + (r - wr) * fr + M.sunGlow[1] * trail
        g = wg + (g - wg) * fr + M.sunGlow[2] * trail
        b = wb + (b - wb) * fr + M.sunGlow[3] * trail
      end
      P[row + x + 1] = packRGBA(r, g, b, 1)
    end
  end
  return P
end

-- ---------------------------------------------------------------------------
--  1997 retro finish: banding (reduced bit depth), ordered or error-diffusion
--  dither, CRT grain, scanlines, vignette, chroma bleed.  Grain is a function of
--  (x, y, f mod loop) so it repeats exactly every loop.  Alpha is preserved.
-- ---------------------------------------------------------------------------
local BAYER8 = {
  0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26, 12, 44, 4, 36, 14, 46, 6, 38,
  60, 28, 52, 20, 62, 30, 54, 22, 3, 35, 11, 43, 1, 33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25,
  15, 47, 7, 39, 13, 45, 5, 37, 63, 31, 55, 23, 61, 29, 53, 21 }
local RETRO_DEPTHS = { { "16-bit (thousands of colours)", 5, 6, 5 }, { "15-bit", 5, 5, 5 },
                       { "12-bit", 4, 4, 4 }, { "8-bit (256 colours, 3-3-2)", 3, 3, 2 } }
local RETRO_DITHERS = { "Ordered 4x4", "Ordered 8x8", "Floyd-Steinberg", "None (pure banding)" }
-- opt: depth (index), dither (index), grain 0..1, scan 0..1, vignette 0..1, chroma (px), seed
local function retroApply(P, W, H, f, opt)
  local dep = RETRO_DEPTHS[opt.depth or 1]
  local lr, lg, lb = (1 << dep[2]) - 1, (1 << dep[3]) - 1, (1 << dep[4]) - 1
  local dith = opt.dither or 1
  local grain = (opt.grain or 0) * 18
  local scan = opt.scan or 0
  local vig = opt.vignette or 0
  local chroma = opt.chroma or 0
  local seed = (opt.seed or 7) * 31 + 5
  local fr = f
  local out = {}
  -- chroma bleed: red sampled left, blue sampled right (integer px)
  local cs = floor(chroma + 0.5)
  local errR, errG, errB, nR, nG, nB
  if dith == 3 then
    errR, errG, errB, nR, nG, nB = {}, {}, {}, {}, {}, {}
    for x = 0, W + 1 do errR[x] = 0; errG[x] = 0; errB[x] = 0; nR[x] = 0; nG[x] = 0; nB[x] = 0 end
  end
  local cx, cy = (W - 1) / 2, (H - 1) / 2
  local vr = 1 / (cx * cx + cy * cy)
  for y = 0, H - 1 do
    local row = y * W
    local sc = 1 - scan * 0.16 * (((y // max(1, floor(H / 270))) % 2))
    if dith == 3 then
      for x = 0, W + 1 do nR[x] = 0; nG[x] = 0; nB[x] = 0 end
    end
    for x = 0, W - 1 do
      local v = P[row + x + 1]
      local a = v >> 24
      if a == 0 then
        out[row + x + 1] = 0
      else
        local r = v & 255
        local g = (v >> 8) & 255
        local b = (v >> 16) & 255
        if cs > 0 then
          local xl, xr = x - cs, x + cs
          if xl < 0 then xl = 0 end
          if xr > W - 1 then xr = W - 1 end
          local vl, vrr = P[row + xl + 1], P[row + xr + 1]
          if (vl >> 24) > 0 then r = (r + (vl & 255)) * 0.5 end
          if (vrr >> 24) > 0 then b = (b + ((vrr >> 16) & 255)) * 0.5 end
        end
        local m = sc
        if vig > 0 then
          local dx, dy = x - cx, y - cy
          m = m * (1 - vig * 0.55 * ((dx * dx + dy * dy) * vr) ^ 1.3)
        end
        local gn = 0
        if grain > 0 then gn = (hash3(x, y, fr, seed) + hash3(x, y, fr, seed + 1) - 1) * grain end
        r = r * m + gn; g = g * m + gn; b = b * m + gn
        local rr, gg, bb
        if dith == 3 then
          r = r + errR[x + 1]; g = g + errG[x + 1]; b = b + errB[x + 1]
          rr = floor(clamp(r, 0, 255) / 255 * lr + 0.5)
          gg = floor(clamp(g, 0, 255) / 255 * lg + 0.5)
          bb = floor(clamp(b, 0, 255) / 255 * lb + 0.5)
          local er, eg, eb = r - rr * 255 / lr, g - gg * 255 / lg, b - bb * 255 / lb
          errR[x + 2] = errR[x + 2] + er * 0.4375; errG[x + 2] = errG[x + 2] + eg * 0.4375; errB[x + 2] = errB[x + 2] + eb * 0.4375
          nR[x] = nR[x] + er * 0.1875; nG[x] = nG[x] + eg * 0.1875; nB[x] = nB[x] + eb * 0.1875
          nR[x + 1] = nR[x + 1] + er * 0.3125; nG[x + 1] = nG[x + 1] + eg * 0.3125; nB[x + 1] = nB[x + 1] + eb * 0.3125
          nR[x + 2] = nR[x + 2] + er * 0.0625; nG[x + 2] = nG[x + 2] + eg * 0.0625; nB[x + 2] = nB[x + 2] + eb * 0.0625
        else
          local th = 0.5
          if dith == 1 then th = (BAYER8[((y % 4) * 2) * 8 + (x % 4) * 2 + 1] / 64) + 0.03125
          elseif dith == 2 then th = (BAYER8[(y % 8) * 8 + (x % 8) + 1] + 0.5) / 64 end
          rr = floor(clamp(r, 0, 255) / 255 * lr + th)
          gg = floor(clamp(g, 0, 255) / 255 * lg + th)
          bb = floor(clamp(b, 0, 255) / 255 * lb + th)
        end
        if rr > lr then rr = lr elseif rr < 0 then rr = 0 end
        if gg > lg then gg = lg elseif gg < 0 then gg = 0 end
        if bb > lb then bb = lb elseif bb < 0 then bb = 0 end
        local r8 = floor(rr * 255 / lr + 0.5)
        local g8 = floor(gg * 255 / lg + 0.5)
        local b8 = floor(bb * 255 / lb + 0.5)
        out[row + x + 1] = r8 | (g8 << 8) | (b8 << 16) | (a << 24)
      end
    end
    if dith == 3 then
      errR, nR = nR, errR; errG, nG = nG, errG; errB, nB = nB, errB
    end
  end
  return out
end
local RETRO_PRESET = { depth = 1, dither = 1, grain = 0.35, scan = 0, vignette = 0, chroma = 0 }

-- separable box blur on a float channel (radius r, wraps nothing: clamps)
local function boxBlur(src, W, H, r, dst)
  dst = dst or {}
  if r < 1 then for k = 1, W * H do dst[k] = src[k] end return dst end
  local tmp = {}
  local inv = 1 / (2 * r + 1)
  for y = 0, H - 1 do
    local row = y * W
    local acc = 0
    for i = -r, r do acc = acc + src[row + clamp(i, 0, W - 1) + 1] end
    for x = 0, W - 1 do
      tmp[row + x + 1] = acc * inv
      local xa, xr = x + r + 1, x - r
      if xa > W - 1 then xa = W - 1 end
      if xr < 0 then xr = 0 end
      acc = acc + src[row + xa + 1] - src[row + xr + 1]
    end
  end
  for x = 0, W - 1 do
    local acc = 0
    for i = -r, r do acc = acc + tmp[clamp(i, 0, H - 1) * W + x + 1] end
    for y = 0, H - 1 do
      dst[y * W + x + 1] = acc * inv
      local ya, yr = y + r + 1, y - r
      if ya > H - 1 then ya = H - 1 end
      if yr < 0 then yr = 0 end
      acc = acc + tmp[ya * W + x + 1] - tmp[yr * W + x + 1]
    end
  end
  return dst
end
-- downsample a float channel by integer factor k (box), and bilinear upsample back
local function downK(src, W, H, k)
  local w, h = ceil(W / k), ceil(H / k)
  local out = {}
  for y = 0, h - 1 do
    for x = 0, w - 1 do
      local s, n = 0, 0
      for yy = y * k, min(H - 1, y * k + k - 1) do
        local row = yy * W
        for xx = x * k, min(W - 1, x * k + k - 1) do s = s + src[row + xx + 1]; n = n + 1 end
      end
      out[y * w + x + 1] = s / n
    end
  end
  return out, w, h
end
local function upK(src, w, h, W, H, k, out)
  out = out or {}
  for y = 0, H - 1 do
    local fy = (y + 0.5) / k - 0.5
    if fy < 0 then fy = 0 end
    local y0 = floor(fy); local ty = fy - y0
    if y0 >= h - 1 then y0 = h - 1; ty = 0 end
    local y1 = min(h - 1, y0 + 1)
    local r0, r1 = y0 * w, y1 * w
    for x = 0, W - 1 do
      local fx = (x + 0.5) / k - 0.5
      if fx < 0 then fx = 0 end
      local x0 = floor(fx); local tx = fx - x0
      if x0 >= w - 1 then x0 = w - 1; tx = 0 end
      local x1 = min(w - 1, x0 + 1)
      local a = src[r0 + x0 + 1] + (src[r0 + x1 + 1] - src[r0 + x0 + 1]) * tx
      local b = src[r1 + x0 + 1] + (src[r1 + x1 + 1] - src[r1 + x0 + 1]) * tx
      out[y * W + x + 1] = a + (b - a) * ty
    end
  end
  return out
end
-- ===========================================================================
--  3D HUB hidden imagery (Christian only): dove, cross, cherubim wings.
--  Anti-aliased coverage masks; each tool decides how the light is drawn.
-- ===========================================================================
local DOVE_PTS = {0.060,0.470,0.070,0.458,0.080,0.447,0.090,0.436,0.100,0.427,0.111,0.419,0.121,0.411,0.132,0.405,0.143,0.400,0.154,0.395,0.166,0.392,0.178,0.391,0.190,0.390,0.204,0.391,0.218,0.392,0.230,0.395,0.241,0.399,0.252,0.403,0.261,0.409,0.270,0.415,0.279,0.421,0.287,0.428,0.295,0.435,0.302,0.443,0.310,0.450,0.315,0.426,0.318,0.401,0.321,0.373,0.323,0.344,0.323,0.312,0.323,0.279,0.321,0.243,0.317,0.206,0.313,0.167,0.307,0.127,0.299,0.084,0.290,0.040,0.297,0.036,0.304,0.035,0.311,0.037,0.318,0.042,0.324,0.048,0.330,0.057,0.336,0.067,0.341,0.079,0.347,0.092,0.351,0.106,0.356,0.121,0.360,0.137,0.367,0.133,0.374,0.132,0.381,0.134,0.388,0.138,0.394,0.145,0.400,0.154,0.406,0.164,0.411,0.176,0.417,0.189,0.421,0.203,0.426,0.218,0.430,0.233,0.437,0.230,0.444,0.229,0.451,0.231,0.458,0.235,0.464,0.242,0.470,0.250,0.476,0.261,0.481,0.273,0.487,0.286,0.491,0.300,0.496,0.315,0.500,0.330,0.511,0.298,0.524,0.265,0.538,0.233,0.556,0.202,0.575,0.172,0.598,0.143,0.623,0.114,0.651,0.088,0.683,0.063,0.718,0.040,0.757,0.019,0.800,0.000,0.807,0.005,0.810,0.011,0.812,0.018,0.811,0.025,0.808,0.034,0.803,0.043,0.796,0.053,0.788,0.063,0.779,0.073,0.768,0.084,0.757,0.095,0.745,0.105,0.752,0.110,0.755,0.116,0.757,0.123,0.756,0.130,0.753,0.139,0.748,0.148,0.741,0.158,0.733,0.168,0.724,0.178,0.713,0.189,0.702,0.200,0.690,0.210,0.697,0.215,0.700,0.221,0.702,0.228,0.701,0.235,0.698,0.244,0.693,0.253,0.686,0.263,0.678,0.273,0.669,0.283,0.658,0.294,0.647,0.305,0.635,0.315,0.642,0.320,0.645,0.326,0.647,0.333,0.646,0.340,0.643,0.349,0.638,0.358,0.631,0.368,0.623,0.378,0.614,0.388,0.603,0.399,0.592,0.410,0.580,0.420,0.605,0.425,0.630,0.428,0.655,0.430,0.680,0.431,0.706,0.431,0.731,0.429,0.757,0.425,0.783,0.419,0.809,0.410,0.836,0.399,0.863,0.386,0.890,0.370,0.900,0.366,0.910,0.362,0.920,0.360,0.929,0.360,0.939,0.360,0.948,0.361,0.956,0.364,0.964,0.367,0.972,0.371,0.978,0.377,0.985,0.383,0.990,0.390,0.984,0.400,0.980,0.409,0.977,0.418,0.977,0.427,0.977,0.436,0.979,0.445,0.981,0.454,0.983,0.463,0.986,0.472,0.988,0.481,0.989,0.490,0.990,0.500,0.983,0.508,0.979,0.516,0.975,0.524,0.973,0.533,0.971,0.541,0.969,0.550,0.967,0.559,0.964,0.567,0.960,0.576,0.956,0.584,0.949,0.592,0.940,0.600,0.920,0.595,0.900,0.589,0.880,0.584,0.860,0.578,0.840,0.572,0.820,0.566,0.800,0.561,0.780,0.556,0.760,0.551,0.740,0.547,0.720,0.543,0.700,0.540,0.669,0.559,0.636,0.575,0.601,0.588,0.564,0.599,0.527,0.607,0.490,0.611,0.453,0.613,0.416,0.611,0.379,0.606,0.344,0.598,0.311,0.586,0.280,0.570,0.265,0.563,0.250,0.555,0.235,0.548,0.221,0.541,0.206,0.534,0.193,0.527,0.179,0.521,0.166,0.516,0.153,0.511,0.142,0.507,0.130,0.503,0.120,0.500,0.115,0.497,0.110,0.495,0.105,0.492,0.100,0.490,0.095,0.487,0.090,0.485,0.085,0.482,0.080,0.480,0.075,0.477,0.070,0.475,0.065,0.473}
-- coverage mask of a polygon (normalised points), 4 sub-scanlines per pixel,
-- exact horizontal coverage.  X = ox + x*sx (mirrored when flip), Y = oy + y*sy
local function polyMask(pts, ox, oy, sx, sy, flip, W, H)
  local n = #pts // 2
  local X, Y = {}, {}
  local minx, maxx, miny, maxy = math.huge, -math.huge, math.huge, -math.huge
  for i = 1, n do
    local px, py = pts[2 * i - 1], pts[2 * i]
    if flip then px = 1 - px end
    X[i] = ox + px * sx; Y[i] = oy + py * sy
    minx = min(minx, X[i]); maxx = max(maxx, X[i]); miny = min(miny, Y[i]); maxy = max(maxy, Y[i])
  end
  local x0, y0 = max(0, floor(minx)), max(0, floor(miny))
  local x1, y1 = min(W - 1, ceil(maxx)), min(H - 1, ceil(maxy))
  local mw, mh = x1 - x0 + 1, y1 - y0 + 1
  local M = {}
  if mw < 1 or mh < 1 then return { x0 = 0, y0 = 0, w = 0, h = 0, M = M } end
  for k = 1, mw * mh do M[k] = 0 end
  local xs = {}
  for py = y0, y1 do
    for sub = 0, 3 do
      local sy_ = py + (sub + 0.5) / 4
      local cnt = 0
      for i = 1, n do
        local j = (i % n) + 1
        local ya, yb = Y[i], Y[j]
        if (ya <= sy_ and yb > sy_) or (yb <= sy_ and ya > sy_) then
          cnt = cnt + 1
          xs[cnt] = X[i] + (sy_ - ya) / (yb - ya) * (X[j] - X[i])
        end
      end
      for i = cnt + 1, #xs do xs[i] = nil end
      table.sort(xs)
      local row = (py - y0) * mw
      for s = 1, cnt - 1, 2 do
        local a, b = xs[s] - x0, xs[s + 1] - x0
        if a < 0 then a = 0 end
        if b > mw then b = mw end
        if b > a then
          local ia, ib = floor(a), floor(b)
          if ia == ib then
            if ia < mw then M[row + ia + 1] = M[row + ia + 1] + (b - a) * 0.25 end
          else
            M[row + ia + 1] = M[row + ia + 1] + (ia + 1 - a) * 0.25
            for q = ia + 1, ib - 1 do M[row + q + 1] = M[row + q + 1] + 0.25 end
            if ib < mw then M[row + ib + 1] = M[row + ib + 1] + (b - ib) * 0.25 end
          end
        end
      end
    end
  end
  for k = 1, mw * mh do if M[k] > 1 then M[k] = 1 end end
  return { x0 = x0, y0 = y0, w = mw, h = mh, M = M }
end

-- dove (flying; faces left unless flip).  (cx, cy) = centre, size = wingspan-ish width
local function doveMask(cx, cy, size, flip, W, H)
  return polyMask(DOVE_PTS, cx - size * 0.5, cy - size * 0.33, size, size, flip, W, H)
end

-- Latin cross, (cx, cy) = centre of the crossing, h = total height, t = bar thickness
local function crossMask(cx, top, h, t, W, H)
  local aw = h * 0.62
  local cy = top + h * 0.30
  local ht = t * 0.5
  local pts = {}
  local function p(x, y) pts[#pts + 1] = x; pts[#pts + 1] = y end
  p(cx - ht, top); p(cx + ht, top); p(cx + ht, cy - ht); p(cx + aw / 2, cy - ht); p(cx + aw / 2, cy + ht)
  p(cx + ht, cy + ht); p(cx + ht, top + h); p(cx - ht, top + h); p(cx - ht, cy + ht); p(cx - aw / 2, cy + ht)
  p(cx - aw / 2, cy - ht); p(cx - ht, cy - ht)
  return polyMask(pts, 0, 0, 1, 1, false, W, H)
end

-- cherubim wings: a pair of raised, feathered wings rooted at (cx, cy); S = wing length
local WING_FEATHERS = nil
local function wingFeathers()
  if WING_FEATHERS then return WING_FEATHERS end
  local F = {}
  local tiers = { { 17, 1.00, 0.058, 0 }, { 13, 0.58, 0.064, 1 }, { 10, 0.33, 0.068, 2 } }
  for _, tr in ipairs(tiers) do
    local n, lk, w, ti = tr[1], tr[2], tr[3], tr[4]
    for i = 0, n - 1 do
      local s = (i + 0.5) / n
      local ax = 0.06 + 0.62 * sin(s * 1.25)
      local ay = -0.04 - 0.70 * (1 - cos(s * 1.5))
      local ang = (-95 + 150 * s ^ 1.2) * PI / 180
      local L = (0.30 + 0.50 * s) * lk
      F[#F + 1] = { ax, ay, ang, L, w * (1 - 0.2 * s), ti }
    end
  end
  table.sort(F, function(a, b) return a[4] > b[4] end)
  WING_FEATHERS = F
  return F
end
local function wingsMask(cx, cy, S, W, H)
  local x0 = max(0, floor(cx - 1.15 * S)); local x1 = min(W - 1, ceil(cx + 1.15 * S))
  local y0 = max(0, floor(cy - 1.25 * S)); local y1 = min(H - 1, ceil(cy + 0.45 * S))
  local mw, mh = x1 - x0 + 1, y1 - y0 + 1
  local M = {}
  if mw < 1 or mh < 1 then return { x0 = 0, y0 = 0, w = 0, h = 0, M = M } end
  for k = 1, mw * mh do M[k] = 0 end
  for side = -1, 1, 2 do
    for _, fe in ipairs(wingFeathers()) do
      local ax, ay, a, L, w, ti = fe[1], fe[2], fe[3], fe[4], fe[5], fe[6]
      local dx, dy = cos(a) * side, -sin(a)
      local bx, by = cx + side * ax * S, cy + ay * S
      local ccx, ccy = bx + dx * S * L * 0.5, by + dy * S * L * 0.5
      local hl, hw = S * L * 0.5, S * w
      local ext = hl + hw
      local fx0, fx1 = max(x0, floor(ccx - ext)), min(x1, ceil(ccx + ext))
      local fy0, fy1 = max(y0, floor(ccy - ext)), min(y1, ceil(ccy + ext))
      local aa = hw * 0.8
      for py = fy0, fy1 do
        local row = (py - y0) * mw
        local qy = py + 0.5 - ccy
        for px = fx0, fx1 do
          local qx = px + 0.5 - ccx
          local u = (qx * dx + qy * dy) / hl
          local v = (-qx * dy + qy * dx) / hw
          local uc = u; if uc < 0 then uc = 0 elseif uc > 1 then uc = 1 end
          local sh = 1 - 0.6 * uc * uc
          if sh < 0.15 then sh = 0.15 end
          local vv = v / sh
          local r = sqrt(u * u + vv * vv)
          local cov = (1 - r) * aa
          if cov > 0 then
            if cov > 1 then cov = 1 end
            local av = abs(v); if av > 1 then av = 1 end
            local shade = (0.70 + 0.30 * (1 - av)) * (1 - 0.10 * ti)
            local k = row + px - x0 + 1
            M[k] = M[k] * (1 - cov) + cov * shade
          end
        end
      end
    end
  end
  return { x0 = x0, y0 = y0, w = mw, h = mh, M = M }
end

-- blurred (glow) copy of a mask, padded by 3r
local function maskGlow(m, r)
  r = max(1, floor(r + 0.5))
  local pad = 3 * r
  local w, h = m.w + 2 * pad, m.h + 2 * pad
  local A = {}
  for k = 1, w * h do A[k] = 0 end
  for y = 0, m.h - 1 do
    for x = 0, m.w - 1 do A[(y + pad) * w + x + pad + 1] = m.M[y * m.w + x + 1] end
  end
  local B = boxBlur(A, w, h, max(1, floor(r)))
  B = boxBlur(B, w, h, max(1, floor(r)))
  return { x0 = m.x0 - pad, y0 = m.y0 - pad, w = w, h = h, M = B }
end
local function maskAt(m, x, y)
  local lx, ly = x - m.x0, y - m.y0
  if lx < 0 or ly < 0 or lx >= m.w or ly >= m.h then return 0 end
  return m.M[ly * m.w + lx + 1]
end

-- pick the dove's x so it sits in open sky: least scenery coverage (OA) in its box,
-- with a mild preference for the side away from the sun
function pickDoveX(OA, W, H, cy, size, pref)
  local best, bx = 1e30, W * 0.5 + pref * W * 0.2
  local hw, hh = size * 0.6, size * 0.4
  for i = 0, 14 do
    local cx = W * (0.15 + i * 0.05)
    local s, n = 0, 0
    for y = max(0, floor(cy - hh)), min(H - 1, floor(cy + hh)), 2 do
      for x = max(0, floor(cx - hw)), min(W - 1, floor(cx + hw)), 2 do
        s = s + (OA[y * W + x + 1] or 0); n = n + 1
      end
    end
    local cost = s / max(1, n) + 0.08 * abs((cx - W * 0.5) / W - pref * 0.2)
    if cost < best then best, bx = cost, cx end
  end
  return bx
end
-- ===========================================================================
--  3D HUB geometry renderer (tools with solid objects).
--  Convex polygons, spheres and vertical cylinders in true perspective.
--  Visibility is resolved on a 2x2 supersampled ID buffer; every pixel is then
--  shaded analytically (ray / primitive intersection), once per distinct
--  primitive under it, so edges are anti-aliased at little cost.
--  Scenery can repeat every PERIOD units in z (and PX in x) for Glide loops.
-- ===========================================================================
local NEAR = 0.35

local function newScene3D(S)
  local G = { prims = {}, S = S }
  local P = G.prims
  -- polygon: verts = { {x,y,z}, ... } (convex, planar, counter-clockwise seen from the front)
  function G.poly(verts, mat, opt)
    local a, b, c = verts[1], verts[2], verts[3]
    local ux, uy, uz = b[1] - a[1], b[2] - a[2], b[3] - a[3]
    local vx, vy, vz = c[1] - a[1], c[2] - a[2], c[3] - a[3]
    local nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    -- robust normal (Newell) for polygons with collinear first vertices
    if abs(nx) + abs(ny) + abs(nz) < 1e-9 then
      nx, ny, nz = 0, 0, 0
      for i = 1, #verts do
        local p, q = verts[i], verts[i % #verts + 1]
        nx = nx + (p[2] - q[2]) * (p[3] + q[3]); ny = ny + (p[3] - q[3]) * (p[1] + q[1]); nz = nz + (p[1] - q[1]) * (p[2] + q[2])
      end
    end
    local l = sqrt(nx * nx + ny * ny + nz * nz)
    if l < 1e-12 then return end
    nx, ny, nz = nx / l, ny / l, nz / l
    if opt and opt.want then
      local w = opt.want
      if nx * w[1] + ny * w[2] + nz * w[3] < 0 then
        local rv = {}
        for i = #verts, 1, -1 do rv[#rv + 1] = verts[i] end
        verts = rv; a = verts[1]
        nx, ny, nz = -nx, -ny, -nz
      end
    end
    local pr = { kind = 1, v = verts, n = { nx, ny, nz }, d = nx * a[1] + ny * a[2] + nz * a[3], mat = mat,
                 double = opt and opt.double, radial = opt and opt.radial, flipRadial = opt and opt.flip,
                 tag = opt and opt.tag }
    P[#P + 1] = pr
    return pr
  end
  -- axis-aligned box
  function G.box(x0, y0, z0, x1, y1, z1, mat, opt)
    G.poly({ { x0, y0, z0 }, { x0, y1, z0 }, { x1, y1, z0 }, { x1, y0, z0 } }, mat, opt)   -- front (-z)
    G.poly({ { x1, y0, z1 }, { x1, y1, z1 }, { x0, y1, z1 }, { x0, y0, z1 } }, mat, opt)   -- back (+z)
    G.poly({ { x0, y0, z1 }, { x0, y1, z1 }, { x0, y1, z0 }, { x0, y0, z0 } }, mat, opt)   -- left (-x)
    G.poly({ { x1, y0, z0 }, { x1, y1, z0 }, { x1, y1, z1 }, { x1, y0, z1 } }, mat, opt)   -- right (+x)
    G.poly({ { x0, y1, z0 }, { x0, y1, z1 }, { x1, y1, z1 }, { x1, y1, z0 } }, mat, opt)   -- top
    if y0 > 0.001 then
      G.poly({ { x0, y0, z1 }, { x0, y0, z0 }, { x1, y0, z0 }, { x1, y0, z1 } }, mat, opt) -- bottom
    end
  end
  -- pyramid / spire cap over a rectangle at height y0 with apex at (ax, y1, az)
  function G.pyramid(x0, z0, x1, z1, y0, y1, mat, opt)
    local ax, az = (x0 + x1) / 2, (z0 + z1) / 2
    local ap = { ax, y1, az }
    G.poly({ { x0, y0, z0 }, ap, { x1, y0, z0 } }, mat, opt)
    G.poly({ { x1, y0, z0 }, ap, { x1, y0, z1 } }, mat, opt)
    G.poly({ { x1, y0, z1 }, ap, { x0, y0, z1 } }, mat, opt)
    G.poly({ { x0, y0, z1 }, ap, { x0, y0, z0 } }, mat, opt)
  end
  function G.sphere(cx, cy, cz, r, yMin, mat, opt)
    local pr = { kind = 2, c = { cx, cy, cz }, r = r, yMin = yMin or -1e9, mat = mat, tag = opt and opt.tag }
    P[#P + 1] = pr
    return pr
  end
  function G.cylinder(cx, cz, r, y0, y1, mat, opt)
    local pr = { kind = 3, c = { cx, 0, cz }, r = r, y0 = y0, y1 = y1, mat = mat, tag = opt and opt.tag }
    P[#P + 1] = pr
    return pr
  end
  -- bounding box of a primitive (world)
  local function bounds(pr)
    if pr.kind == 1 then
      local x0, y0, z0, x1, y1, z1 = 1e9, 1e9, 1e9, -1e9, -1e9, -1e9
      for _, v in ipairs(pr.v) do
        x0 = min(x0, v[1]); y0 = min(y0, v[2]); z0 = min(z0, v[3])
        x1 = max(x1, v[1]); y1 = max(y1, v[2]); z1 = max(z1, v[3])
      end
      return x0, y0, z0, x1, y1, z1
    elseif pr.kind == 2 then
      local c, r = pr.c, pr.r
      return c[1] - r, max(c[2] - r, pr.yMin), c[3] - r, c[1] + r, c[2] + r, c[3] + r
    else
      local c, r = pr.c, pr.r
      return c[1] - r, pr.y0, c[3] - r, c[1] + r, pr.y1, c[3] + r
    end
  end

  -- -----------------------------------------------------------------------
  --  render.  cam = { x, y, z } (world).  opt.PZ / opt.PX = repeat periods
  --  (0 = no repeat), opt.far = max distance.  shade(inst, px, py, pz (camera
  --  relative hit), nx, ny, nz, dx, dy, dz (unit view dir), t (=Z), sx, sy)
  --  -> r, g, b.  Returns premultiplied float RGBA tables + Z table.
  -- -----------------------------------------------------------------------
  function G.render(cam, shade, opt)
    local W, H, f, cx, hz = S.W, S.H, S.f, S.cx, S.hz
    local PZ, PX, FAR = opt.PZ or 0, opt.PX or 0, opt.far or 800
    local W2, H2 = W * 2, H * 2
    local f2 = f * 2
    -- instances
    local inst = {}
    for _, pr in ipairs(P) do
      local x0, y0, z0, x1, y1, z1 = bounds(pr)
      local kz0, kz1, kx0, kx1 = 0, 0, 0, 0
      if PZ > 0 then
        kz0 = floor((cam[3] + NEAR - z1) / PZ) ; kz1 = floor((cam[3] + FAR - z0) / PZ) + 1
      end
      if PX > 0 then
        -- lateral reach grows with distance: |x| <= Z * W/(2f) + margin
        local reach = (FAR) * (W / (2 * f)) + 10
        kx0 = floor((cam[1] - reach - x1) / PX); kx1 = floor((cam[1] + reach - x0) / PX) + 1
      end
      local once = pr.mat and pr.mat.once
      if once and PZ > 0 then
        -- a single copy of the hero: the one whose anchor lies in [-24, PZ - 24) ahead
        local k = ceil((cam[3] - 24 - once) / PZ)
        kz0, kz1 = k, k
        kx0, kx1 = 0, 0
      end
      for kz = kz0, kz1 do
        local oz = kz * PZ
        local zn, zf = z0 + oz - cam[3], z1 + oz - cam[3]
        local fade = nil
        if once and opt.onceFade and PZ > 0 then
          local rz = once + oz - cam[3]
          local fz = 1 - smoothstep(PZ - 56, PZ - 26, rz)
          if fz < 1 then fade = fz end
        end
        if zf > NEAR and zn < FAR and (fade == nil or fade > 0.001) then
          for kx = kx0, kx1 do
            local ox = kx * PX
            local xa, xb = x0 + ox - cam[1], x1 + ox - cam[1]
            -- frustum test on the box (horizontal)
            local zz = max(zf, NEAR)
            local lim = zz * (W * 0.5 + 4) / f
            if xb > -lim - 1 and xa < lim + 1 then
              inst[#inst + 1] = { pr = pr, ox = ox - cam[1], oy = -cam[2], oz = oz - cam[3], fade = fade }
            end
          end
        end
      end
    end
    -- buffers (2x), only the rows that can be covered
    local ID, IZ = {}, {}
    local rowMin, rowMax = H2, -1
    local function setRows(a, b)
      if a < rowMin then rowMin = a end
      if b > rowMax then rowMax = b end
    end
    -- first pass: project, collect raster jobs
    local jobs = {}
    for ii, it in ipairs(inst) do
      local pr = it.pr
      if pr.kind == 1 then
        -- camera-relative plane
        local n = pr.n
        local D = pr.d + n[1] * it.ox + n[2] * it.oy + n[3] * it.oz
        local front = D < 0          -- camera (origin) on the front side when n.(0 - p) > 0  <=> D < 0
        if front or pr.double then
          -- clip polygon to Z > NEAR
          local vs = pr.v
          local cl = {}
          local nv = #vs
          for i = 1, nv do
            local a, b = vs[i], vs[i % nv + 1]
            local ax, ay, az = a[1] + it.ox, a[2] + it.oy, a[3] + it.oz
            local bx, by, bz = b[1] + it.ox, b[2] + it.oy, b[3] + it.oz
            if az >= NEAR then cl[#cl + 1] = { ax, ay, az } end
            if (az >= NEAR) ~= (bz >= NEAR) then
              local tt = (NEAR - az) / (bz - az)
              cl[#cl + 1] = { ax + (bx - ax) * tt, ay + (by - ay) * tt, NEAR }
            end
          end
          if #cl >= 3 then
            local sxs, sys = {}, {}
            local ymn, ymx = 1e9, -1e9
            local xmn, xmx = 1e9, -1e9
            for i, v in ipairs(cl) do
              local sx = (cx + f * v[1] / v[3]) * 2
              local sy = (hz - f * v[2] / v[3]) * 2
              sxs[i] = sx; sys[i] = sy
              if sy < ymn then ymn = sy end
              if sy > ymx then ymx = sy end
              if sx < xmn then xmn = sx end
              if sx > xmx then xmx = sx end
            end
            if xmx >= 0 and xmn < W2 and ymx >= 0 and ymn < H2 then
              -- inverse depth plane: 1/Z = (n.x*xn + n.y*yn + n.z) / D  (xn, yn normalised coords)
              local Dd = D
              if Dd == 0 then Dd = -1e-9 end
              jobs[#jobs + 1] = { k = 1, id = ii, sx = sxs, sy = sys, y0 = max(0, floor(ymn)), y1 = min(H2 - 1, ceil(ymx)),
                ax = n[1] / Dd, ay = n[2] / Dd, az = n[3] / Dd }
              setRows(max(0, floor(ymn)), min(H2 - 1, ceil(ymx)))
            end
          end
        end
      else
        -- sphere / cylinder: screen bbox from the 8 corners of its box
        local x0, y0, z0, x1, y1, z1 = bounds(pr)
        x0, x1 = x0 + it.ox, x1 + it.ox
        y0, y1 = y0 + it.oy, y1 + it.oy
        z0, z1 = z0 + it.oz, z1 + it.oz
        if z1 > NEAR then
          local zn = max(z0, NEAR)
          local sxa, sxb, sya, syb = 1e9, -1e9, 1e9, -1e9
          for _, X in ipairs({ x0, x1 }) do
            for _, Y in ipairs({ y0, y1 }) do
              for _, Z in ipairs({ zn, z1 }) do
                local sx = (cx + f * X / Z) * 2
                local sy = (hz - f * Y / Z) * 2
                sxa = min(sxa, sx); sxb = max(sxb, sx); sya = min(sya, sy); syb = max(syb, sy)
              end
            end
          end
          if sxb >= 0 and sxa < W2 and syb >= 0 and sya < H2 then
            jobs[#jobs + 1] = { k = pr.kind, id = ii, x0 = max(0, floor(sxa) - 1), x1 = min(W2 - 1, ceil(sxb) + 1),
              y0 = max(0, floor(sya) - 1), y1 = min(H2 - 1, ceil(syb) + 1) }
            setRows(max(0, floor(sya) - 1), min(H2 - 1, ceil(syb) + 1))
          end
        end
      end
    end
    -- outputs
    local N = W * H
    local OR, OG, OB, OA, OZ = {}, {}, {}, {}, {}
    local ER, EG, EB = {}, {}, {}
    for k = 1, N do OR[k] = 0; OG[k] = 0; OB[k] = 0; OA[k] = 0; ER[k] = 0; EG[k] = 0; EB[k] = 0 end
    if rowMax < rowMin then return OR, OG, OB, OA, OZ, inst, ER, EG, EB end
    rowMin = (rowMin // 2) * 2
    rowMax = min(H2 - 1, (rowMax // 2) * 2 + 1)
    for r = rowMin, rowMax do
      local base = r * W2
      for x = 0, W2 - 1 do ID[base + x + 1] = 0; IZ[base + x + 1] = 0 end
    end
    -- raster
    local xs = {}
    for _, jb in ipairs(jobs) do
      local id = jb.id
      if jb.k == 1 then
        local sxs, sys = jb.sx, jb.sy
        local nv = #sxs
        local ax, ay, az = jb.ax, jb.ay, jb.az
        for r = jb.y0, jb.y1 do
          local yc = r + 0.5
          local cnt = 0
          for i = 1, nv do
            local j = i % nv + 1
            local ya, yb = sys[i], sys[j]
            if (ya <= yc and yb > yc) or (yb <= yc and ya > yc) then
              cnt = cnt + 1
              xs[cnt] = sxs[i] + (yc - ya) / (yb - ya) * (sxs[j] - sxs[i])
            end
          end
          if cnt >= 2 then
            local xl, xr = xs[1], xs[2]
            for i = 3, cnt do if xs[i] < xl then xl = xs[i] end; if xs[i] > xr then xr = xs[i] end end
            if xl > xr then xl, xr = xr, xl end
            local i0 = ceil(xl - 0.5); local i1 = floor(xr - 0.5)
            if i0 < 0 then i0 = 0 end
            if i1 > W2 - 1 then i1 = W2 - 1 end
            if i1 >= i0 then
              local yn = (hz - yc * 0.5) / f
              local cst = ay * yn + az
              local base = r * W2 + 1
              local inv2f = 1 / f2
              for i = i0, i1 do
                local xn = ((i + 0.5) - 2 * cx) * inv2f
                local iz = ax * xn + cst
                -- iz = -1/Z for front faces (D < 0): store 1/Z as positive
                if iz < 0 then iz = -iz end
                local k = base + i
                if iz > IZ[k] then IZ[k] = iz; ID[k] = id end
              end
            end
          end
        end
      else
        local it = inst[id]
        local pr = it.pr
        local Cx, Cy, Cz = pr.c[1] + it.ox, pr.c[2] + it.oy, pr.c[3] + it.oz
        local rr = pr.r
        local inv2f = 1 / f2
        for r = jb.y0, jb.y1 do
          local yn = (hz - (r + 0.5) * 0.5) / f
          local base = r * W2 + 1
          for i = jb.x0, jb.x1 do
            local xn = ((i + 0.5) - 2 * cx) * inv2f
            local t = nil
            if jb.k == 2 then
              -- |t d - C|^2 = r^2 with d = (xn, yn, 1)
              local A = xn * xn + yn * yn + 1
              local B = xn * Cx + yn * Cy + Cz
              local Cc = Cx * Cx + Cy * Cy + Cz * Cz - rr * rr
              local disc = B * B - A * Cc
              if disc >= 0 then
                local sq = sqrt(disc)
                local t1 = (B - sq) / A
                if t1 > NEAR and t1 * yn >= pr.yMin + it.oy then t = t1
                else
                  local t2 = (B + sq) / A
                  if t2 > NEAR and t2 * yn >= pr.yMin + it.oy and t1 * yn < pr.yMin + it.oy then t = nil end
                end
              end
            else
              local A = xn * xn + 1
              local B = xn * Cx + Cz
              local Cc = Cx * Cx + Cz * Cz - rr * rr
              local disc = B * B - A * Cc
              if disc >= 0 then
                local t1 = (B - sqrt(disc)) / A
                local y = t1 * yn
                if t1 > NEAR and y >= pr.y0 + it.oy and y <= pr.y1 + it.oy then t = t1
                elseif t1 > NEAR and y > pr.y1 + it.oy and yn < 0 then
                  -- top cap
                  local tc = (pr.y1 + it.oy) / yn
                  local hx, hz_ = tc * xn - Cx, tc - Cz
                  if tc > NEAR and hx * hx + hz_ * hz_ <= rr * rr then t = tc end
                end
              end
            end
            if t then
              local iz = 1 / t
              local k = base + i
              if iz > IZ[k] then IZ[k] = iz; ID[k] = id end
            end
          end
        end
      end
    end
    -- shading
    local function hitOf(it, xn, yn, Zhint)
      local pr = it.pr
      if pr.kind == 1 then
        local n = pr.n
        local D = pr.d + n[1] * it.ox + n[2] * it.oy + n[3] * it.oz
        local den = n[1] * xn + n[2] * yn + n[3]
        local t = (den ~= 0) and (D / den) or Zhint
        if t <= 0 then t = Zhint end
        local px, py, pz = xn * t, yn * t, t
        local nx, ny, nz = n[1], n[2], n[3]
        if pr.radial then
          local a = pr.radial            -- { ax, ay, az, dx, dy, dz } axis point + unit direction (world)
          local qx, qy, qz = px - (a[1] + it.ox), py - (a[2] + it.oy), pz - (a[3] + it.oz)
          local dd = qx * a[4] + qy * a[5] + qz * a[6]
          qx, qy, qz = qx - a[4] * dd, qy - a[5] * dd, qz - a[6] * dd
          local l = sqrt(qx * qx + qy * qy + qz * qz)
          if l > 1e-9 then
            local sgn = pr.flipRadial and -1 or 1
            nx, ny, nz = qx / l * sgn, qy / l * sgn, qz / l * sgn
          end
        end
        if D > 0 then nx, ny, nz = -nx, -ny, -nz end     -- double-sided seen from behind
        return t, px, py, pz, nx, ny, nz
      elseif pr.kind == 2 then
        local Cx, Cy, Cz = pr.c[1] + it.ox, pr.c[2] + it.oy, pr.c[3] + it.oz
        local A = xn * xn + yn * yn + 1
        local B = xn * Cx + yn * Cy + Cz
        local Cc = Cx * Cx + Cy * Cy + Cz * Cz - pr.r * pr.r
        local disc = B * B - A * Cc
        local t = Zhint
        if disc >= 0 then t = (B - sqrt(disc)) / A end
        local px, py, pz = xn * t, yn * t, t
        local nx, ny, nz = (px - Cx) / pr.r, (py - Cy) / pr.r, (pz - Cz) / pr.r
        return t, px, py, pz, nx, ny, nz
      else
        local Cx, Cz = pr.c[1] + it.ox, pr.c[3] + it.oz
        local t = Zhint
        local px, py, pz = xn * t, yn * t, t
        if py >= pr.y1 + it.oy - 1e-4 * t then return t, px, py, pz, 0, 1, 0 end
        local nx, nz = px - Cx, pz - Cz
        local l = sqrt(nx * nx + nz * nz)
        if l < 1e-9 then l = 1 end
        return t, px, py, pz, nx / l, 0, nz / l
      end
    end
    local yr0, yr1 = rowMin // 2, min(H - 1, rowMax // 2)
    local ids, cnts, zs, sxa, sya = {}, {}, {}, {}, {}
    local sid, sk = {}, {}
    local offx = { 0.25, 0.75, 0.25, 0.75 }
    local offy = { 0.25, 0.25, 0.75, 0.75 }
    for y = yr0, yr1 do
      local r0 = (2 * y) * W2 + 1
      local r1 = r0 + W2
      for x = 0, W - 1 do
        local k00, k10 = r0 + 2 * x, r0 + 2 * x + 1
        local k01, k11 = r1 + 2 * x, r1 + 2 * x + 1
        local a, b, c, d = ID[k00], ID[k10], ID[k01], ID[k11]
        if a ~= 0 or b ~= 0 or c ~= 0 or d ~= 0 then
          local k = y * W + x + 1
          if a == b and b == c and c == d then
            local it = inst[a]
            local xn = (x + 0.5 - cx) / f
            local yn = (hz - y - 0.5) / f
            local Zh = 4 / (IZ[k00] + IZ[k10] + IZ[k01] + IZ[k11])
            local t, px, py, pz, nx, ny, nz = hitOf(it, xn, yn, Zh)
            local il = 1 / sqrt(xn * xn + yn * yn + 1)
            local r, g, bb, er, eg, eb = shade(it, px, py, pz, nx, ny, nz, xn * il, yn * il, il, t, x, y)
            local fd = it.fade
            if fd then
              OR[k] = r * fd; OG[k] = g * fd; OB[k] = bb * fd; OA[k] = fd
              if fd >= 0.5 then OZ[k] = t end
              if er then ER[k] = er * fd; EG[k] = eg * fd; EB[k] = eb * fd end
            else
              OR[k] = r; OG[k] = g; OB[k] = bb; OA[k] = 1; OZ[k] = t
              if er then ER[k] = er; EG[k] = eg; EB[k] = eb end
            end
          else
            -- mixed pixel: shade each distinct primitive at the mean of its samples
            local nd = 0
            sid[1], sid[2], sid[3], sid[4] = a, b, c, d
            sk[1], sk[2], sk[3], sk[4] = k00, k10, k01, k11
            for s = 1, 4 do
              local idv = sid[s]
              if idv ~= 0 then
                local found = false
                for q = 1, nd do
                  if ids[q] == idv then
                    cnts[q] = cnts[q] + 1; sxa[q] = sxa[q] + offx[s]; sya[q] = sya[q] + offy[s]; zs[q] = zs[q] + IZ[sk[s]]
                    found = true; break
                  end
                end
                if not found then
                  nd = nd + 1; ids[nd] = idv; cnts[nd] = 1; sxa[nd] = offx[s]; sya[nd] = offy[s]; zs[nd] = IZ[sk[s]]
                end
              end
            end
            local rr, gg, bb, aa, zmin, cmax = 0, 0, 0, 0, nil, 0
            for q = 1, nd do
              local it = inst[ids[q]]
              local c_ = cnts[q]
              local xn = (x + sxa[q] / c_ - cx) / f
              local yn = (hz - y - sya[q] / c_) / f
              local Zh = c_ / zs[q]
              local t, px, py, pz, nx, ny, nz = hitOf(it, xn, yn, Zh)
              local il = 1 / sqrt(xn * xn + yn * yn + 1)
              local r, g, b2, er, eg, eb = shade(it, px, py, pz, nx, ny, nz, xn * il, yn * il, il, t, x, y)
              local w = c_ * 0.25 * (it.fade or 1)
              rr = rr + r * w; gg = gg + g * w; bb = bb + b2 * w; aa = aa + w
              if er then ER[k] = ER[k] + er * w; EG[k] = EG[k] + eg * w; EB[k] = EB[k] + eb * w end
              if c_ > cmax or (c_ == cmax and t < zmin) then cmax = c_; zmin = t end
            end
            OR[k] = rr; OG[k] = gg; OB[k] = bb; OA[k] = aa
            if aa >= 0.5 then OZ[k] = zmin end
          end
        end
      end
    end
    return OR, OG, OB, OA, OZ, inst, ER, EG, EB
  end
  return G
end

-- ---------------------------------------------------------------------------
--  Screen-space planar reflection about the ground plane y = 0.
--  CR,CG,CB: scene colours (floats); Z: per-pixel depth (nil = sky / far).
--  A point at depth Z on row y reflects to row 2*yb(Z) - y, yb(Z) = hz + f*camH/Z.
--  Returns reflection colour tables for rows below the horizon (holes filled
--  from above) and a table that says where real reflected content landed.
-- ---------------------------------------------------------------------------
local function ssrReflect(S, CR, CG, CB, Z)
  local W, H, f, hz, camH = S.W, S.H, S.f, S.hz, S.camH
  local RR, RG, RB, RZ = {}, {}, {}, {}
  local N = W * H
  local fc = f * camH
  local hzRow = floor(hz)
  for x = 0, W - 1 do
    for y = 0, H - 1 do
      local k = y * W + x + 1
      local z = Z and Z[k] or nil
      local yc = y + 0.5
      local gz = (yc > hz) and fc / (yc - hz) or nil
      -- ground pixels (depth equal to the plane's) do not reflect
      local isGround = false
      if gz and (not z or z >= gz * 0.985) then isGround = true end
      if not isGround then
        local yb
        if z and z < 1e8 then yb = hz + fc / z else yb = hz end
        local ty = 2 * yb - yc
        local y0, y1 = floor(ty - 0.5), floor(ty + 0.5)
        local zz = z or 1e9
        for yy = y0, y1 do
          if yy > hzRow and yy < H then
            local kk = yy * W + x + 1
            local oz = RZ[kk]
            if not oz or zz < oz then
              RZ[kk] = zz; RR[kk] = CR[k]; RG[kk] = CG[k]; RB[kk] = CB[k]
            end
          end
        end
      end
    end
    -- fill holes from above
    local lr, lg, lb = nil, nil, nil
    for y = hzRow, H - 1 do
      local k = y * W + x + 1
      if RR[k] then lr, lg, lb = RR[k], RG[k], RB[k]
      elseif lr then RR[k], RG[k], RB[k] = lr, lg, lb
      else
        local km = max(0, floor(2 * hz - y - 0.5)) * W + x + 1
        RR[k], RG[k], RB[k] = CR[km], CG[km], CB[km]
        lr, lg, lb = RR[k], RG[k], RB[k]
      end
    end
  end
  return RR, RG, RB, RZ
end

-- environment lookup for reflective materials: direction -> colour, from the
-- composite where it is visible (sky region), else the mood sky model.
local function makeEnv(S, CR, CG, CB, D8)
  local W, H, f, cx, hz = S.W, S.H, S.f, S.cx, S.hz
  local M = S.mood
  local gr, gg, gb = M.ground[1], M.ground[2], M.ground[3]
  return function(dx, dy, dz)
    if dz < 0.05 then
      dz = abs(dz) + 0.05
      local il = 1 / sqrt(dx * dx + dy * dy + dz * dz)
      dx, dy, dz = dx * il, dy * il, dz * il
    end
    if dy >= 0 then
      local sx = cx + f * dx / dz
      local sy = hz - f * dy / dz
      if sx >= 0 and sx < W and sy >= 0 and sy < hz and CR then
        local ix, iy = floor(sx), floor(sy)
        local k = iy * W + ix + 1
        if not D8 or D8[k] >= 250 then return CR[k], CG[k], CB[k] end
      end
      if sy < 0 and CR and sx >= 0 and sx < W then
        -- above the frame: top row of the composite blended toward the model sky
        local k = floor(sx) + 1
        local r, g, b = S.skyDir(dx, dy, dz)
        local t = clamp(-sy / (H * 0.5), 0, 1)
        return CR[k] + (r - CR[k]) * t, CG[k] + (g - CG[k]) * t, CB[k] + (b - CB[k]) * t
      end
      return S.skyDir(dx, dy, dz)
    end
    -- below the horizon: dark ground with the horizon colour near grazing
    local hr, hg, hb = S.skyDir(dx, 0, dz)
    local t = clamp(-dy * 6, 0, 1)
    return hr + (gr - hr) * t, hg + (gg - hg) * t, hb + (gb - hb) * t
  end
end

-- ---------------------------------------------------------------------------
--  Reflective / matte ground plane (y = 0), shared by Monolith City, Domes &
--  Bridges and Mirror Ground.  pl = { mat, refl 0..1, gloss 0..1, tile, shadow
--  (table 0..1 per pixel or nil), camX, camZ, t }.  Writes into OR..OA/OZ
--  (premultiplied) under whatever is already there.
-- ---------------------------------------------------------------------------
local PLAINS = { { "none", "None (transparent)" }, { "mirror", "Mirror plain" }, { "blackglass", "Black glass" },
                 { "checker", "Glossy checkerboard" }, { "marble", "Polished marble" }, { "grid", "Glowing grid" },
                 { "matte", "Matte plain" } }
local MARBLE_TEX = nil
local function renderPlain(S, pl, CR, CG, CB, Zs, OR, OG, OB, OA, OZ)
  local W, H, f, cx, hz = S.W, S.H, S.f, S.cx, S.hz
  local M = S.mood
  local mat = pl.mat
  if mat == "none" then return end
  local camX, camZ = pl.camX or 0, pl.camZ or 0
  local hzRow = floor(hz)
  local fc = f * S.camH
  -- reflection of the scene (scene = CR.. composited with what is in OR.. already)
  local RR, RG, RB
  if mat ~= "matte" then
    local SR, SG, SB, SZ = {}, {}, {}, {}
    for k = 1, W * H do
      local a = OA[k]
      SR[k] = OR[k] + CR[k] * (1 - a); SG[k] = OG[k] + CG[k] * (1 - a); SB[k] = OB[k] + CB[k] * (1 - a)
      local z = OZ[k]
      if not z or (a < 0.5) then z = Zs and Zs[k] or nil end
      SZ[k] = z
    end
    RR, RG, RB = ssrReflect(S, SR, SG, SB, SZ)
    -- glossy blur: per-column box blur whose radius grows with distance below the horizon
    local gloss = pl.gloss or 0
    if gloss > 0.01 then
      local cs = {}
      for x = 0, W - 1 do
        for _, ch in ipairs({ RR, RG, RB }) do
          local acc = 0
          cs[hzRow] = 0
          for y = hzRow + 1, H - 1 do acc = acc + ch[y * W + x + 1]; cs[y] = acc end
          for y = H - 1, hzRow + 1, -1 do
            local r = floor(gloss * (y - hz) * 0.22 + 0.5)
            if r >= 1 then
              local a0, b0 = max(hzRow, y - r - 1), min(H - 1, y + r)
              ch[y * W + x + 1] = (cs[b0] - cs[a0]) / (b0 - a0)
            end
          end
        end
      end
    end
  end
  if mat == "marble" and not MARBLE_TEX then MARBLE_TEX = makeFbmTex(256, 256, 77, { oct = 6, base = 4, gain = 0.6 }) end
  local tile = pl.tile or 8
  local refl = pl.refl or 0.8
  local sd = S.sun.d
  local sunc = M.sunCol
  local shadow = pl.shadow
  local ga, gb_ = M.glowA, M.glowB
  local hr0 = M.haze
  for y = hzRow, H - 1 do
    local yc = y + 0.5
    if yc > hz then
      local Z = fc / (yc - hz)
      local el = (yc - hz) / f
      local il = 1 / sqrt(el * el + 1)
      local cosv = el * il
      local c5 = 1 - cosv; c5 = c5 * c5 * c5 * c5 * c5
      local fw = Z / f / tile * 1.4            -- pixel footprint in tiles (anti-aliasing)
      local row = y * W
      local fogA = 1 - exp(-Z / (M.hazeDist * 1.3))
      for x = 0, W - 1 do
        local k = row + x + 1
        local a0 = OA[k]
        if a0 < 0.999 and (not Zs or not Zs[k] or Zs[k] >= Z * 0.985) then
          local X = (x + 0.5 - cx) * Z / f + camX
          local Zw = Z + camZ
          local br, bg, bb, r0
          if mat == "mirror" then br, bg, bb, r0 = M.water[1] * 0.6, M.water[2] * 0.6, M.water[3] * 0.6, 0.78
          elseif mat == "blackglass" then br, bg, bb, r0 = 0.012, 0.012, 0.018, 0.10
          elseif mat == "checker" or mat == "grid" or mat == "marble" or mat == "matte" then
            local u, v = X / tile, Zw / tile
            if mat == "checker" then
              local cu = (u % 2 < 1) and 1 or -1
              local cv = (v % 2 < 1) and 1 or -1
              local c = (cu * cv > 0) and 1 or 0
              -- box-filter the edges and fade to grey when tiles get smaller than a pixel
              local eu = min(u % 1, 1 - u % 1) / max(1e-6, fw)
              local ev = min(v % 1, 1 - v % 1) / max(1e-6, fw)
              local e = min(1, min(eu, ev) * 2)
              local cc = 0.5 + (c - 0.5) * e
              local blend = clamp(1.6 - fw * 2.2, 0, 1)
              cc = 0.5 + (cc - 0.5) * blend
              local lo, hi = 0.05, 0.62
              local l = lo + (hi - lo) * cc
              br, bg, bb = l * (0.85 + 0.15 * hr0[1]), l * (0.85 + 0.15 * hr0[2]), l * (0.85 + 0.15 * hr0[3])
              r0 = 0.14
            elseif mat == "grid" then
              local gu = min(u % 1, 1 - u % 1) / max(1e-6, fw)
              local gv = min(v % 1, 1 - v % 1) / max(1e-6, fw)
              local dmin = min(gu, gv) * 0.7
              local line = (exp(-dmin * dmin) + 0.35 * exp(-dmin * 0.35)) * clamp(1.6 - fw * 1.0, 0, 1)
              br, bg, bb = 0.01 + ga[1] * line * 0.9, 0.012 + ga[2] * line * 0.9, 0.02 + ga[3] * line * 0.9
              r0 = 0.08
            elseif mat == "marble" then
              -- periodic in Zw with period 128 (= one glide loop): 2 texels / unit, vein phase 16*pi per 128
              local n = texSample(MARBLE_TEX, 256, 256, X * 2.0, Zw * 2.0)
              local vein = abs(sin((X * 0.9 + n * 9) * 1.3 + Zw * 0.39269908169872414))
              vein = vein ^ 0.25
              local cu = ((floor(u) + floor(v)) % 2 == 0) and 1 or 0.86
              local l = (0.55 + 0.30 * vein) * cu
              br, bg, bb = l * (0.92 + 0.08 * hr0[1]), l * (0.90 + 0.08 * hr0[2]), l * (0.88 + 0.08 * hr0[3])
              local seam_ = min(min(u % 1, 1 - u % 1), min(v % 1, 1 - v % 1)) / max(1e-6, fw)
              if seam_ < 1 then local s2 = 0.75 + 0.25 * seam_; br, bg, bb = br * s2, bg * s2, bb * s2 end
              r0 = 0.10
            else
              br, bg, bb = M.ground[1] * 1.6 + 0.04, M.ground[2] * 1.6 + 0.04, M.ground[3] * 1.6 + 0.04
              r0 = 0
            end
          end
          local sh = shadow and shadow[k] or 0
          local lit = (1 - sh * 0.78)
          local ndl = sd[2]
          -- diffuse light on the plain (sun from above + ambient)
          local dr = br * (M.amb[1] * 0.9 + M.light[1] * max(0, ndl) * 1.6 * lit)
          local dg = bg * (M.amb[2] * 0.9 + M.light[2] * max(0, ndl) * 1.6 * lit)
          local db = bb * (M.amb[3] * 0.9 + M.light[3] * max(0, ndl) * 1.6 * lit)
          if mat == "grid" then dr, dg, db = br, bg, bb end
          local R = 0
          if r0 > 0 then R = (r0 + (1 - r0) * c5) * refl end
          if mat == "mirror" then R = (0.55 + 0.45 * c5) * refl end
          local r, g, b = dr, dg, db
          if RR then
            r = dr * (1 - R) + RR[k] * R; g = dg * (1 - R) + RG[k] * R; b = db * (1 - R) + RB[k] * R
          end
          -- glossy sun highlight
          if mat ~= "matte" then
            local xn_ = (x + 0.5 - cx) / f
            local iv = 1 / sqrt(xn_ * xn_ + el * el + 1)
            local rdot = (xn_ * sd[1] + el * sd[2] + sd[3]) * iv
            if rdot > 1 then rdot = 1 end
            local gl_ = pl.gloss or 0
            local sp = (exp((rdot - 1) * (250 + (1 - gl_) * 4000)) * 0.6 + exp((rdot - 1) * 120) * 0.06) * lit
            r = r + sunc[1] * sp; g = g + sunc[2] * sp; b = b + sunc[3] * sp
          end
          -- distance haze toward the horizon colour
          local kh = (hzRow - 1) * W + x + 1
          if kh < 1 then kh = x + 1 end
          local hr, hg, hb = CR[kh], CG[kh], CB[kh]
          r = r + (hr - r) * fogA; g = g + (hg - g) * fogA; b = b + (hb - b) * fogA
          -- under what is already drawn (premultiplied)
          local inv = 1 - a0
          OR[k] = OR[k] + r * inv; OG[k] = OG[k] + g * inv; OB[k] = OB[k] + b * inv; OA[k] = 1
          if not OZ[k] or a0 < 0.5 then OZ[k] = Z end
        end
      end
    end
  end
end

-- ground shadows of convex solids: each item = list of world points; the shadow is
-- the convex hull of the points projected along the sun onto y = 0.  Returns a
-- per-pixel shadow mask (0..1, 2x2 supersampled) for rows below the horizon.
local function groundShadows(S, solids, camX, camZ, PZ, PX)
  local W, H, f, cx, hz = S.W, S.H, S.f, S.cx, S.hz
  local L = S.sun.d
  local mask = {}
  if L[2] < 0.03 then return mask end
  local ly = max(L[2], 0.06)
  local hzRow = floor(hz)
  local hulls = {}
  for _, pts in ipairs(solids) do
    local P2 = {}
    for _, p in ipairs(pts) do
      local s = p[2] / ly
      P2[#P2 + 1] = { p[1] - L[1] * s, p[3] - L[3] * s }
    end
    table.sort(P2, function(a, b) return a[1] < b[1] or (a[1] == b[1] and a[2] < b[2]) end)
    local hull = {}
    local function cross(o, a, b) return (a[1] - o[1]) * (b[2] - o[2]) - (a[2] - o[2]) * (b[1] - o[1]) end
    for _, p in ipairs(P2) do
      while #hull >= 2 and cross(hull[#hull - 1], hull[#hull], p) <= 0 do hull[#hull] = nil end
      hull[#hull + 1] = p
    end
    local lower = #hull + 1
    for i = #P2 - 1, 1, -1 do
      local p = P2[i]
      while #hull >= lower and cross(hull[#hull - 1], hull[#hull], p) <= 0 do hull[#hull] = nil end
      hull[#hull + 1] = p
    end
    hull[#hull] = nil
    hulls[#hulls + 1] = hull
    if pts.once then hulls.once = hulls.once or {}; hulls.once[hull] = pts.once end
  end
  local W2 = W * 2
  local SS = {}
  local FAR = 700
  local xs = {}
  for _, hull in ipairs(hulls) do
    local x0, x1, z0, z1 = 1e9, -1e9, 1e9, -1e9
    for _, p in ipairs(hull) do x0 = min(x0, p[1]); x1 = max(x1, p[1]); z0 = min(z0, p[2]); z1 = max(z1, p[2]) end
    local kz0, kz1, kx0, kx1 = 0, 0, 0, 0
    if PZ > 0 then kz0 = floor((camZ + NEAR - z1) / PZ); kz1 = floor((camZ + FAR - z0) / PZ) + 1 end
    if PX > 0 then local reach = FAR * W / (2 * f) + 10; kx0 = floor((camX - reach - x1) / PX); kx1 = floor((camX + reach - x0) / PX) + 1 end
    if hulls.once and hulls.once[hull] and PZ > 0 then
      local k = ceil((camZ - 24 - hulls.once[hull]) / PZ); kz0, kz1 = k, k; kx0, kx1 = 0, 0
    end
    for kz = kz0, kz1 do
      for kx = kx0, kx1 do
        local ox, oz = kx * PX - camX, kz * PZ - camZ
        -- clip hull to z > NEAR (camera relative), project to 2x screen
        local cl = {}
        local n = #hull
        for i = 1, n do
          local a, b = hull[i], hull[i % n + 1]
          local ax, az, bx, bz = a[1] + ox, a[2] + oz, b[1] + ox, b[2] + oz
          if az >= NEAR then cl[#cl + 1] = { ax, az } end
          if (az >= NEAR) ~= (bz >= NEAR) then
            local tt = (NEAR - az) / (bz - az)
            cl[#cl + 1] = { ax + (bx - ax) * tt, NEAR }
          end
        end
        if #cl >= 3 then
          local sxs, sys = {}, {}
          local ymn, ymx = 1e9, -1e9
          for i, v in ipairs(cl) do
            sxs[i] = (cx + f * v[1] / v[2]) * 2
            sys[i] = (hz + f * S.camH / v[2]) * 2
            ymn = min(ymn, sys[i]); ymx = max(ymx, sys[i])
          end
          local nv = #cl
          for r = max(0, floor(ymn)), min(H * 2 - 1, ceil(ymx)) do
            local yc = r + 0.5
            local cnt = 0
            for i = 1, nv do
              local j = i % nv + 1
              local ya, yb = sys[i], sys[j]
              if (ya <= yc and yb > yc) or (yb <= yc and ya > yc) then
                cnt = cnt + 1; xs[cnt] = sxs[i] + (yc - ya) / (yb - ya) * (sxs[j] - sxs[i])
              end
            end
            if cnt >= 2 then
              local xl, xr = xs[1], xs[2]
              for i = 3, cnt do xl = min(xl, xs[i]); xr = max(xr, xs[i]) end
              if xl > xr then xl, xr = xr, xl end
              local i0, i1 = max(0, ceil(xl - 0.5)), min(W2 - 1, floor(xr - 0.5))
              local base = r * W2 + 1
              for i = i0, i1 do SS[base + i] = true end
            end
          end
        end
      end
    end
  end
  for y = hzRow, H - 1 do
    local r0, r1 = 2 * y * W2 + 1, (2 * y + 1) * W2 + 1
    for x = 0, W - 1 do
      local c = 0
      if SS[r0 + 2 * x] then c = c + 1 end
      if SS[r0 + 2 * x + 1] then c = c + 1 end
      if SS[r1 + 2 * x] then c = c + 1 end
      if SS[r1 + 2 * x + 1] then c = c + 1 end
      if c > 0 then mask[y * W + x + 1] = c * 0.25 end
    end
  end
  return mask
end

-- premultiplied float layer -> packed straight-alpha pixels
local function packPremul(OR, OG, OB, OA, N, out)
  out = out or {}
  for k = 1, N do
    local a = OA[k]
    if a <= 0.002 then out[k] = 0
    else
      if a > 1 then a = 1 end
      local ia = 1 / a
      out[k] = packRGBA(OR[k] * ia, OG[k] * ia, OB[k] * ia, a)
    end
  end
  return out
end

-- soft bloom of an emission buffer, added to a premultiplied layer
local function addBloom(S, ER, EG, EB, OR, OG, OB, OA, strength)
  local W, H = S.W, S.H
  local k4 = max(2, floor(4 * S.scale + 0.5))
  local tot = 0
  for k = 1, W * H do tot = tot + ER[k] + EG[k] + EB[k] end
  if tot <= 0 then return end
  local outs = {}
  for ci, ch in ipairs({ ER, EG, EB }) do
    local d, w, h = downK(ch, W, H, k4)
    local r = max(1, floor(3 * S.scale / k4 * 4 + 0.5))
    d = boxBlur(d, w, h, r); d = boxBlur(d, w, h, r)
    local d2 = boxBlur(d, w, h, r * 3); d2 = boxBlur(d2, w, h, r * 3)
    for i = 1, w * h do d[i] = d[i] * 0.6 + d2[i] * 0.55 end
    outs[ci] = upK(d, w, h, W, H, k4)
  end
  local BR, BG, BB = outs[1], outs[2], outs[3]
  for k = 1, W * H do
    local r, g, b = BR[k] * strength, BG[k] * strength, BB[k] * strength
    if r + g + b > 0.0005 then
      local a = OA[k]
      local l = (0.3 * r + 0.55 * g + 0.15 * b)
      if l > 1 then l = 1 end
      OR[k] = OR[k] + r + ER[k]; OG[k] = OG[k] + g + EG[k]; OB[k] = OB[k] + b + EB[k]
      OA[k] = a + l * (1 - a)
    else
      OR[k] = OR[k] + ER[k]; OG[k] = OG[k] + EG[k]; OB[k] = OB[k] + EB[k]
    end
  end
end

-- mark every primitive / solid added since (np, ns) as the single-copy hero
local function markOnce(G, solids, np, ns, anchorZ)
  for i = np + 1, #G.prims do
    local pr = G.prims[i]
    pr.mat = setmetatable({ once = anchorZ }, { __index = pr.mat })
  end
  for i = ns + 1, #solids do solids[i].once = anchorZ end
end
-- ===========================================================================
--  DOMES & BRIDGES  -  glassy domes, arches and bridge spans in perspective
-- ===========================================================================
local TOOL = {
  id = "domes", title = "Domes & Bridges", layerName = "Domes & Bridges",
  blurb = { "Glass, pearl and gold domes on drums, arched bridges and arcades in",
            "true perspective, standing on a mirror, water-glass or marble plain." },
  kind = "scenery", blend = "normal", usesCam = true,
  timeHint = "Still: 2-4 s at 540x540.  Animate, 128 frames: about 1-2 min.",
  options = {
    { id = "layout", label = "Layout", type = "combo", default = "domecity",
      options = { { "domecity", "Dome city and bridge" }, { "bridge", "Grand viaduct" },
                  { "arcade", "Arcades in perspective" }, { "greatdome", "One great dome" } } },
    { id = "material", label = "Material", type = "combo", default = "mixed",
      options = { { "mixed", "Mixed (glass domes, marble arches)" }, { "glass", "Ribbed glass" }, { "pearl", "Pearl" },
                  { "gold", "Gold" }, { "marble", "White marble" }, { "chrome", "Chrome" } } },
    { id = "ground", label = "Ground", type = "combo", default = "mirror", options = PLAINS },
    { id = "count", label = "Domes %", type = "slider", min = 20, max = 200, default = 100 },
    { id = "scale", label = "Dome size %", type = "slider", min = 50, max = 200, default = 100 },
    { id = "haze", label = "Haze %", type = "slider", min = 0, max = 200, default = 100 },
    { id = "shimmer", label = "Glass shimmer", type = "check", text = "Light drifts over the glass (animate)", default = true },
  },
  hidden = { { "none", "None" }, { "cross", "Cross atop the dome" }, { "cathedral", "Cathedral spires" },
             { "dove", "Dove in the sky" } },
}

function TOOL.build(ctx)
  local S, O = ctx.S, ctx.O
  local W, H, M = S.W, S.H, S.mood
  local N = W * H
  local rng = newRng(S.seed * 13 + 5)
  local G = newScene3D(S)
  local PZ = S.P
  local sz = O.scale / 100
  local matMode = O.material
  local solids = {}
  local function domeMat() if matMode == "mixed" then return (rng() < 0.7) and "glass" or "pearl" end return matMode end
  local function archMat() if matMode == "mixed" then return "marble" end
  if matMode == "glass" then return "marble" end return matMode end
  local function mk(kind) return { kind = kind, ph = rng() } end
  local function ring(x, z, r, y)
    local pts = {}
    for i = 0, 7 do local a = i / 8 * TAU; pts[#pts + 1] = { x + cos(a) * r, y, z + sin(a) * r } end
    return pts
  end
  local great = nil
  -- dome on a drum; returns the top height
  local function dome(x, z, R, drumH, kind, lantern)
    local m = mk(kind)
    local dm = mk((kind == "glass") and "marble" or kind)
    if drumH > 0 then G.cylinder(x, z, R * 1.0, 0, drumH, dm) end
    G.sphere(x, drumH, z, R, drumH, m)
    m.center = { x, drumH, z }; m.R = R
    local top = drumH + R
    local pts = ring(x, z, R, 0)
    for _, p in ipairs(ring(x, z, R, drumH)) do pts[#pts + 1] = p end
    pts[#pts + 1] = { x, top, z }
    if lantern then
      local lr = R * 0.15
      local lm = mk((kind == "glass") and "gold" or kind)
      G.cylinder(x, z, lr, top - R * 0.03, top + R * 0.28, lm)
      G.sphere(x, top + R * 0.28, z, lr, top + R * 0.28, lm)
      top = top + R * 0.28 + lr
      pts[#pts + 1] = { x, top, z }
    end
    solids[#solids + 1] = pts
    return top
  end
  -- a straight arched bridge along x at depth z: spans from xa to xb, arch radius r
  local function bridgeX(xa, xb, z, r, spring, deckH, depth, kind)
    local m = mk(kind)
    local pier = r * 0.55
    local mod = 2 * r + pier
    local z0, z1 = z - depth / 2, z + depth / 2
    -- align so an arch opening is centred on x = 0 (the glide path)
    xa = -(pier + r) - ceil((-(pier + r) - xa) / mod) * mod
    local x = xa
    local nseg = 12
    local deckTop = spring + r + deckH
    while x < xb do
      -- pier
      G.box(x, 0, z0, x + pier, spring, z1, m)
      local cx_ = x + pier + r
      for i = 0, nseg - 1 do
        local a0, a1 = PI - i / nseg * PI, PI - (i + 1) / nseg * PI
        local ix0, iy0 = cx_ + cos(a0) * r, spring + sin(a0) * r
        local ix1, iy1 = cx_ + cos(a1) * r, spring + sin(a1) * r
        -- spandrel strip, front and back
        G.poly({ { ix0, iy0, z0 }, { ix1, iy1, z0 }, { ix1, deckTop, z0 }, { ix0, deckTop, z0 } }, m, { want = { 0, 0, -1 } })
        G.poly({ { ix0, iy0, z1 }, { ix1, iy1, z1 }, { ix1, deckTop, z1 }, { ix0, deckTop, z1 } }, m, { want = { 0, 0, 1 } })
        -- intrados (curved underside), normal toward the arch centre
        local am = (a0 + a1) / 2
        G.poly({ { ix0, iy0, z0 }, { ix1, iy1, z0 }, { ix1, iy1, z1 }, { ix0, iy0, z1 } }, m,
          { want = { -cos(am), -sin(am), 0 }, radial = { cx_, spring, 0, 0, 0, 1 }, flip = true })
      end
      -- the pier continues up to the deck between arches
      G.box(x, spring, z0, x + pier, deckTop, z1, m)
      x = x + mod
    end
    -- deck slab with a cornice
    G.box(xa, deckTop, z0 - 0.15, x, deckTop + 0.35, z1 + 0.15, m)
    solids[#solids + 1] = { { xa, 0, z0 }, { x, 0, z0 }, { xa, 0, z1 }, { x, 0, z1 }, { xa, deckTop, z0 }, { x, deckTop, z0 }, { xa, deckTop, z1 }, { x, deckTop, z1 } }
    return deckTop
  end
  -- arcade along z (arch planes face +-x) at lateral position x
  local function arcadeZ(x, za, zb, r, spring, depth, kind, side)
    local m = mk(kind)
    local pier = r * 0.5
    local x0, x1 = x - depth / 2, x + depth / 2
    local nseg = 10
    local z = za
    local top = spring + r + 0.8
    while z < zb do
      G.box(x0, 0, z, x1, top, z + pier, m)
      local cz = z + pier + r
      for i = 0, nseg - 1 do
        local a0, a1 = PI - i / nseg * PI, PI - (i + 1) / nseg * PI
        local iz0, iy0 = cz + cos(a0) * r, spring + sin(a0) * r
        local iz1, iy1 = cz + cos(a1) * r, spring + sin(a1) * r
        G.poly({ { x0, iy0, iz0 }, { x0, iy1, iz1 }, { x0, top, iz1 }, { x0, top, iz0 } }, m, { want = { -1, 0, 0 } })
        G.poly({ { x1, iy0, iz0 }, { x1, iy1, iz1 }, { x1, top, iz1 }, { x1, top, iz0 } }, m, { want = { 1, 0, 0 } })
        local am = (a0 + a1) / 2
        G.poly({ { x0, iy0, iz0 }, { x0, iy1, iz1 }, { x1, iy1, iz1 }, { x1, iy0, iz0 } }, m,
          { want = { 0, -sin(am), -cos(am) }, radial = { 0, spring, cz, 1, 0, 0 }, flip = true })
      end
      z = z + 2 * r + pier
    end
    G.box(x0 - 0.12, top, za, x1 + 0.12, top + 0.4, z, m)
    solids[#solids + 1] = { { x0, 0, za }, { x1, 0, za }, { x0, 0, z }, { x1, 0, z }, { x0, top, za }, { x1, top, za }, { x0, top, z }, { x1, top, z } }
  end
  local layout = O.layout
  local nd = O.count / 100
  local heroX, heroZ, heroTop
  if layout == "domecity" then
    bridgeX(-150, 150, 30, 1.3, 0.4, 0.35, 1.6, archMat())
    local placed = {}
    for i = 1, floor(9 * nd + 2) do
      local R = (2.5 + rng() ^ 1.5 * 8) * sz
      local x, z
      for _ = 1, 30 do
        x = (rng() - 0.5) * 120; z = 50 + rng() * 75
        local ok = abs(x) > R + 3
        for _, p in ipairs(placed) do if (p[1] - x) ^ 2 + (p[2] - z) ^ 2 < (p[3] + R + 2) ^ 2 then ok = false end end
        if ok then break end
      end
      placed[#placed + 1] = { x, z, R }
      dome(x, z, R, R * (0.3 + rng() * 0.5), domeMat(), rng() < 0.6)
    end
    heroX, heroZ = 0, 78
  elseif layout == "bridge" then
    bridgeX(-200, 200, 40, 4.5, 3.5, 1.2, 3.0, archMat())
    bridgeX(-200, 200, 95, 3.0, 6.0, 0.8, 2.0, archMat())
    for i = 1, floor(5 * nd + 1) do
      local R = (3 + rng() * 7) * sz
      dome((rng() - 0.5) * 140, 105 + rng() * 25, R, R * 0.4, domeMat(), rng() < 0.5)
    end
    heroX, heroZ = 8, 100
  elseif layout == "arcade" then
    arcadeZ(-8, 6, 120, 2.2, 3.0, 1.4, archMat(), -1)
    arcadeZ(8, 6, 120, 2.2, 3.0, 1.4, archMat(), 1)
    for i = 1, floor(6 * nd + 1) do
      local R = (2 + rng() * 5) * sz
      local x = (rng() < 0.5 and -1 or 1) * (16 + rng() * 40)
      dome(x, 20 + rng() * 100, R, R * 0.5, domeMat(), rng() < 0.5)
    end
    heroX, heroZ = 0, 112
  else -- one great dome
    heroX, heroZ = (S.glide > 0) and (((S.sc.sunx > 50) and -1 or 1) * 26 * sz) or 0, 86
    for i = 1, 4 do
      local a = (i - 0.5) / 4 * TAU
      local R = 5 * sz
      dome(heroX + cos(a) * 26 * sz, heroZ + sin(a) * 20 * sz, R, R * 0.6, domeMat(), true)
    end
    bridgeX(-150, 150, 36, 1.3, 0.4, 0.35, 1.6, archMat())
  end
  -- the hero: a great dome (or cathedral) that can carry the cross
  local hid = S.hidden
  if S.glide > 0 and layout ~= "greatdome" then
    -- keep the glide path clear: the hero stands beside it
    local hs = (S.sc.sunx > 50) and -1 or 1
    heroX = hs * ((layout == "greatdome") and 26 or 16) * sz
  end
  local holy = { kind = "holy", c = { 1.0, 0.86, 0.50 } }
  if layout == "greatdome" or hid == "cross" or hid == "cathedral" then
    -- clear the hero's footprint
    local keep = {}
    for _, pr in ipairs(G.prims) do
      local cx_, cz_
      if pr.kind ~= 1 then cx_, cz_ = pr.c[1], pr.c[3] end
      if not (cx_ and abs(cx_ - heroX) < 22 * sz and abs(cz_ - heroZ) < 22 * sz) or layout == "greatdome" then keep[#keep + 1] = pr end
    end
    for i = #G.prims, 1, -1 do G.prims[i] = nil end
    for i, pr in ipairs(keep) do G.prims[i] = pr end
  end
  local np0, ns0 = #G.prims, #solids
  if hid == "cathedral" then
    local s = sz
    local mk_ = (matMode == "mixed" or matMode == "glass") and "marble" or matMode
    local mm = mk(mk_)
    G.box(heroX - 4, 0, heroZ - 2, heroX + 4, 9 * s, heroZ + 14, mm)
    for side = -1, 1, 2 do
      local tx = heroX + side * 4.6
      G.box(tx - 1.6, 0, heroZ - 4.6, tx + 1.6, 18 * s, heroZ - 1.4, mm)
      G.pyramid(tx - 1.6, heroZ - 4.6, tx + 1.6, heroZ - 1.4, 18 * s, 30 * s, mm)
    end
    G.box(heroX - 2, 9 * s, heroZ + 4, heroX + 2, 16 * s, heroZ + 8, mm)
    G.pyramid(heroX - 2, heroZ + 4, heroX + 2, heroZ + 8, 16 * s, 34 * s, mm)
    local top = 34 * s
    G.box(heroX - 0.16, top - 0.3, heroZ + 6 - 0.16, heroX + 0.16, top + 3.2, heroZ + 6 + 0.16, holy)
    G.box(heroX - 1.0, top + 1.7, heroZ + 6 - 0.16, heroX + 1.0, top + 2.02, heroZ + 6 + 0.16, holy)
    solids[#solids + 1] = { { heroX - 6, 0, heroZ - 5 }, { heroX + 6, 0, heroZ - 5 }, { heroX - 6, 0, heroZ + 14 }, { heroX + 6, 0, heroZ + 14 }, { heroX, top + 3, heroZ + 6 } }
  elseif layout == "greatdome" or hid == "cross" then
    local R = ((layout == "greatdome") and 16 or 9) * sz
    local kind = (matMode == "mixed") and "glass" or matMode
    local top = dome(heroX, heroZ, R, R * 0.55, kind, true)
    great = { x = heroX, z = heroZ, top = top }
    if hid == "cross" then
      local ch, t = 3.6 * sz * (R / 9), 0.28 * sz * (R / 9)
      local cy = top + ch * 0.66
      G.box(heroX - t / 2, top - 0.1, heroZ - t / 2, heroX + t / 2, top + ch, heroZ + t / 2, holy)
      G.box(heroX - ch * 0.31, cy - t / 2, heroZ - t / 2, heroX + ch * 0.31, cy + t / 2, heroZ + t / 2, holy)
    end
  end
  if layout == "greatdome" or hid == "cross" or hid == "cathedral" then markOnce(G, solids, np0, ns0, heroZ) end
  local dmk, dgl = nil, nil
  local wantDove = (hid == "dove")

  -- ---------------------------------------------------------------- shading
  local sd, sd2 = S.sun.d, S.sun2.d
  local twin = S.twin
  local Lc, L2c, amb = M.light, M.sun2Col, M.amb
  local env
  local ground = O.ground
  local mirrorGround = (ground == "mirror" or ground == "blackglass")
  local hazeK = O.haze / 100
  local hazeD = M.hazeDist
  local CR, CG, CB
  local curT = 0
  local shimmer = O.shimmer and S.anim
  local f, cx, hz = S.f, S.cx, S.hz
  local refrK = 0.06 * min(W, H)
  local function shade(it, px, py, pz, nx, ny, nz, dx, dy, dz, t, sx, sy)
    local m = it.pr.mat
    local kind = m.kind
    local wy = py - it.oy
    local vn = dx * nx + dy * ny + dz * nz
    if vn > 0 then nx, ny, nz = -nx, -ny, -nz; vn = -vn end
    local rx, ry, rz = dx - 2 * vn * nx, dy - 2 * vn * ny, dz - 2 * vn * nz
    local ndl = nx * sd[1] + ny * sd[2] + nz * sd[3]
    local rdl = rx * sd[1] + ry * sd[2] + rz * sd[3]
    local er, eg, eb
    if ry < 0 and mirrorGround then er, eg, eb = env(rx, -ry, rz); er, eg, eb = er * 0.75, eg * 0.75, eb * 0.75
    else er, eg, eb = env(rx, ry, rz) end
    local c5 = 1 + vn; if c5 < 0 then c5 = 0 end
    c5 = c5 * c5 * c5 * c5 * c5
    local dif = max(0, ndl)
    local dif2 = twin and max(0, nx * sd2[1] + ny * sd2[2] + nz * sd2[3]) or 0
    local skyl = 0.55 + 0.45 * ny
    local ao = 0.6 + 0.4 * smoothstep(0, 2.5, wy)
    local r, g, b
    local emr, emg, emb = 0, 0, 0
    if kind == "glass" then
      -- refraction of what is behind, fresnel reflection, gold ribs
      local qx = floor(sx + nx * refrK * (0.4 + 0.6 * c5) + 0.5)
      local qy = floor(sy - ny * refrK * 0.5 + 0.5)
      if qx < 0 then qx = 0 elseif qx > W - 1 then qx = W - 1 end
      if qy < 0 then qy = 0 elseif qy > H - 1 then qy = H - 1 end
      local kq = qy * W + qx + 1
      local F = 0.05 + 0.95 * c5
      r = CR[kq] * 0.80 * (1 - F) + er * F
      g = CG[kq] * 0.92 * (1 - F) + eg * F
      b = CB[kq] * 1.00 * (1 - F) + eb * F
      if shimmer then
        local sh = 0.5 + 0.5 * sin(TAU * (curT + m.ph) + (nx * 3 + ny * 5))
        local a = sh ^ 6 * 0.25
        r = r + Lc[1] * a; g = g + Lc[2] * a; b = b + Lc[3] * a
      end
      local cm = m.center
      if cm then
        local ox, oy, oz = (px - it.ox - cm[1]) / m.R, (wy - cm[2]) / m.R, (pz - it.oz - cm[3]) / m.R
        local lon = atan(oz, ox)
        local lat = math.asin(clamp(oy, -1, 1))
        local w = 0.012 + t * 0.0009 / m.R
        local rl = abs(sin(lon * 6)) / max(0.05, cos(lat))
        local pl = abs(sin(lat * 4))
        local rib = max(1 - smoothstep(0, w * 6, rl), 1 - smoothstep(0, w * 3, pl))
        if rib > 0 then
          local gr, gg, gb = 1.0 * (0.25 + 0.9 * dif) + er * 0.4, 0.78 * (0.25 + 0.9 * dif) + eg * 0.3, 0.42 * (0.25 + 0.9 * dif) + eb * 0.2
          r = r + (gr - r) * rib; g = g + (gg - g) * rib; b = b + (gb - b) * rib
        end
      end
      local sp = exp((rdl - 1) * 20000) * 3 + exp((rdl - 1) * 250) * 0.18
      r = r + Lc[1] * sp; g = g + Lc[2] * sp; b = b + Lc[3] * sp
    elseif kind == "chrome" or kind == "gold" then
      local c = (kind == "gold") and { 1.0, 0.76, 0.36 } or { 0.92, 0.94, 0.98 }
      local F = 0.6 + 0.4 * c5
      r = er * c[1] * F; g = eg * c[2] * F; b = eb * c[3] * F
      local sp = exp((rdl - 1) * 20000) * 3 + exp((rdl - 1) * 250) * 0.18
      r = r + Lc[1] * c[1] * sp + c[1] * amb[1] * 0.08; g = g + Lc[2] * c[2] * sp + c[2] * amb[2] * 0.08; b = b + Lc[3] * c[3] * sp + c[3] * amb[3] * 0.08
    elseif kind == "holy" then
      local c = m.c
      local l = 0.8 + 0.5 * dif
      r, g, b = c[1] * l, c[2] * l, c[3] * l
      emr, emg, emb = c[1] * 1.3, c[2] * 1.3, c[3] * 1.2
    else -- marble / pearl
      local c = (kind == "pearl") and { 0.90, 0.88, 0.93 } or { 0.86, 0.84, 0.80 }
      local irid = (kind == "pearl") and (0.5 + 0.5 * sin(vn * 10 + wy * 0.3)) or 0.5
      local fr_, fg_, fb_ = env(nx, abs(ny) * 0.5 + 0.05, nz)
      local lr = (amb[1] * skyl * 0.5 + fr_ * 0.55 + Lc[1] * dif * 1.3 + L2c[1] * dif2 * 0.5) * ao
      local lg = (amb[2] * skyl * 0.5 + fg_ * 0.55 + Lc[2] * dif * 1.3 + L2c[2] * dif2 * 0.5) * ao
      local lb = (amb[3] * skyl * 0.5 + fb_ * 0.55 + Lc[3] * dif * 1.3 + L2c[3] * dif2 * 0.5) * ao
      r = c[1] * (0.92 + 0.12 * irid) * lr; g = c[2] * (1.04 - 0.12 * irid) * lg; b = c[3] * lb
      local F = (kind == "pearl") and (0.06 + 0.5 * c5) or (0.03 + 0.25 * c5)
      r = r * (1 - F) + er * F; g = g * (1 - F) + eg * F; b = b * (1 - F) + eb * F
      local sp = exp((rdl - 1) * 300) * 0.25
      r = r + Lc[1] * sp; g = g + Lc[2] * sp; b = b + Lc[3] * sp
    end
    if twin and kind ~= "marble" then
      local rd2 = rx * sd2[1] + ry * sd2[2] + rz * sd2[3]
      local sp2 = exp((rd2 - 1) * 20000) * 2 + exp((rd2 - 1) * 300) * 0.08
      r = r + L2c[1] * sp2; g = g + L2c[2] * sp2; b = b + L2c[3] * sp2
    end
    if hazeK > 0 then
      local fa = (1 - exp(-t / hazeD)) * hazeK
      if fa > 0.92 then fa = 0.92 end
      local kh = max(0, floor(hz) - 1) * W + sx + 1
      local hr, hg, hb = CR[kh] * 0.6 + M.haze[1] * 0.4, CG[kh] * 0.6 + M.haze[2] * 0.4, CB[kh] * 0.6 + M.haze[3] * 0.4
      r = r + (hr - r) * fa; g = g + (hg - g) * fa; b = b + (hb - b) * fa
    end
    return r, g, b, emr, emg, emb
  end

  local R_ = {}
  R_.depthStatic = (not S.anim) or S.glide == 0
  local out = {}
  local compP, geo, gnd = nil, nil, nil
  local timeDep = shimmer
  local function copyT(a) local b = {}; for k = 1, N do b[k] = a[k] end; return b end
  function R_.frame(fr, t)
    curT = t
    local P = ctx.getComp(fr)
    if P ~= compP then
      compP = P
      CR, CG, CB = toFloat(P, N)
      R_.D8 = ctx.getDepth(fr)
      env = makeEnv(S, CR, CG, CB, R_.D8)
      geo = nil
    end
    local camZ = (S.glide > 0) and (t * PZ * S.glide) or 0
    if not geo or S.glide > 0 or timeDep then
      local OR, OG, OB, OA, OZ, inst, ER, EG, EB = G.render({ 0, S.camH, camZ }, shade, { PZ = PZ, PX = 0, far = 700, onceFade = S.glide > 0 })
      local D8 = R_.D8
      if D8 then
        for k = 1, N do
          local z = OZ[k]
          if OA[k] > 0 and z and decDepth(D8[k]) < z then OR[k] = 0; OG[k] = 0; OB[k] = 0; OA[k] = 0; OZ[k] = nil; ER[k] = 0; EG[k] = 0; EB[k] = 0 end
        end
      end
      if ground ~= "none" then
        local shadow = groundShadows(S, solids, 0, camZ, PZ, 0)
        local Zs = nil
        if D8 then Zs = {}; for k = 1, N do local d = D8[k]; if d < 255 then Zs[k] = decDepth(d) end end end
        renderPlain(S, { mat = ground, refl = 0.92, gloss = (ground == "marble") and 0.25 or ((ground == "checker") and 0.12 or 0.02),
          tile = 8, shadow = shadow, camX = 0, camZ = camZ, t = t }, CR, CG, CB, Zs, OR, OG, OB, OA, OZ)
      end
      addBloom(S, ER, EG, EB, OR, OG, OB, OA, 0.9)
      geo = { OR, OG, OB, OA, OZ }
    end
    local OR, OG, OB, OA, OZ = geo[1], geo[2], geo[3], geo[4], geo[5]
    if wantDove and not dmk then
      if S.glide > 0 and fr ~= 0 then
        local f0 = R_.frame
        f0(0, 0)
        return R_.frame(fr, t)
      end
      local mn = min(W, H)
      local side = (S.sc.sunx > 50) and -1 or 1
      local cy, ds = max(mn * 0.11, S.hz * 0.21), 0.14 * mn
      local dx_ = pickDoveX(OA, W, H, cy, ds, side)
      dmk = doveMask(dx_, cy, ds, dx_ < W * 0.5, W, H)
      dgl = maskGlow(dmk, 0.012 * mn)
    end
    if dmk then
      OR, OG, OB, OA = copyT(OR), copyT(OG), copyT(OB), copyT(OA)
      local pulse = 0.92 + 0.08 * sin(TAU * t)
      for y = max(0, dgl.y0), min(floor(S.hz), dgl.y0 + dgl.h - 1) do
        for x = max(0, dgl.x0), min(W - 1, dgl.x0 + dgl.w - 1) do
          local mm = maskAt(dmk, x, y)
          local gl = dgl.M[(y - dgl.y0) * dgl.w + (x - dgl.x0) + 1]
          local a = (mm * 0.85 + gl * 0.5) * pulse
          if a > 0.002 then
            local k = y * W + x + 1
            OR[k] = OR[k] + a; OG[k] = OG[k] + a * 0.97; OB[k] = OB[k] + a * 0.9
            OA[k] = OA[k] + min(1, a) * (1 - OA[k])
          end
        end
      end
    end
    packPremul(OR, OG, OB, OA, N, out)
    return out, OZ
  end
  return R_
end
-- ===========================================================================
--  3D HUB host (identical in every tool): dialog, scene settings, rendering
--  loop with live progress, output to an own layer or a new sprite, the shared
--  hidden "3D Depth" layer, and the headless test parameters.
-- ===========================================================================
local DEPTH_LAYER = "3D Depth"
local FRAMECHOICES = { 64, 96, 128, 160, 192, 256 }
local SIZES = { { "540 x 540", 540, 540 }, { "720 x 720", 720, 720 }, { "1080 x 1080", 1080, 1080 },
                { "1280 x 720", 1280, 720 }, { "1920 x 1080", 1920, 1080 }, { "1080 x 1920", 1080, 1920 } }
local CAMS = { { "still", "Still camera" }, { "glide", "Glide forward" }, { "glide2", "Glide forward x2" } }

local function findDepthLayer(spr)
  if not spr then return nil end
  for _, l in ipairs(spr.layers) do
    if l.name == DEPTH_LAYER and l.isImage then return l end
  end
  return nil
end

-- read one frame of the depth layer into a d8 table (255 = far) or nil
local function readDepth(spr, layer, frameNo, W, H)
  if not layer then return nil end
  local cel = layer:cel(frameNo) or layer:cel(1)
  if not cel then return nil end
  local img = Image(W, H, ColorMode.RGB)
  img:clear(0xFFFFFFFF)
  img:drawImage(cel.image, cel.position)
  local s = img.bytes
  local D = {}
  local n = W * H
  local byte = string.byte
  -- red = whole depth code, blue = its fraction in 1/256 steps (255 = sky)
  local k = 1
  for i = 1, n do
    local r = byte(s, k)
    if r >= 255 then D[i] = 255 else D[i] = r + byte(s, k + 2) / 256 end
    k = k + 4
  end
  return D
end

local function depthImage(D, W, H)
  local P = {}
  for i = 1, W * H do
    local d = D[i]
    if d >= 255 then P[i] = 0xFFFFFFFF
    else
      local r = floor(d)
      local fr = floor((d - r) * 256)
      if fr > 255 then fr = 255 end
      P[i] = r | (r << 8) | (fr << 16) | 0xFF000000
    end
  end
  local img = Image(W, H, ColorMode.RGB)
  img.bytes = packRows(P, W, H)
  return img
end

local function optById(list, id)
  for i, o in ipairs(list) do if o[1] == id or o[2] == id then return o, i end end
  return nil
end

-- --------------------------------------------------------------------------
--  configuration (defaults <- scene in the active sprite <- params / dialog)
-- --------------------------------------------------------------------------
local function defaultCfg(spr, params)
  local sc = sceneParse(spr and spr.data or nil)
  local cfg = {
    target = "layer", sizeIdx = 1, mode = "still",
    seed = 7, nf = sc.nf, ms = sc.ms, mood = sc.mood, hz = sc.hz, sunx = sc.sunx, sunel = sc.sunel,
    cam = sc.cam, twin = sc.twin, hidden = "none", retro = false, opts = {}, sceneFound = sc.found,
    debug = params and params.debug ~= nil,
  }
  if spr and #spr.frames > 1 then
    cfg.nf = #spr.frames; cfg.mode = "anim"
  end
  local RESERVED = { size = 1, w = 1, h = 1, target = 1, mode = 1, frames = 1, seed = 1, nframes = 1, ms = 1, mood = 1, hz = 1,
    sunx = 1, sunel = 1, cam = 1, hidden = 1, retro = 1, outdir = 1, dump = 1, save = 1, debug = 1, convert = 1, layers = 1,
    nowrap = 1, autoexit = 1, keepopen = 1, usecomp = 1, verbose = 1, roll = 1, ok = 1, cancel = 1, twin = 1, bar = 1, dice = 1, msg = 1, nf = 1, stop = 1 }
  for _, o in ipairs(TOOL.options) do
    assert(not RESERVED[o.id], "option id clashes with a host id: " .. o.id)
    cfg.opts[o.id] = o.default
  end
  params = params or {}
  if params.target then cfg.target = (params.target == "new") and "new" or "layer" end
  if params.mode then cfg.mode = (params.mode == "anim" or params.mode == "animate") and "anim" or "still" end
  if params.frames and not params.mode then cfg.mode = "anim" end
  cfg.seed = tonumber(params.seed) or cfg.seed
  cfg.nf = tonumber(params.nframes) or cfg.nf
  cfg.ms = tonumber(params.ms) or cfg.ms
  if params.mood then cfg.mood = moodByName(params.mood).id end
  cfg.hz = tonumber(params.hz) or cfg.hz
  cfg.sunx = tonumber(params.sunx) or cfg.sunx
  cfg.sunel = tonumber(params.sunel) or cfg.sunel
  if params.cam then cfg.cam = params.cam end
  if params.hidden then cfg.hidden = params.hidden end
  if params.retro then cfg.retro = params.retro ~= "0" end
  if params.size then
    local s = tonumber(params.size) or 540
    cfg.sizeW, cfg.sizeH = s, s
  end
  if params.w then cfg.sizeW = tonumber(params.w); cfg.sizeH = tonumber(params.h or params.w) end
  for _, o in ipairs(TOOL.options) do
    local v = params[o.id]
    if v ~= nil then
      if o.type == "combo" then
        local e = optById(o.options, v)
        if e then cfg.opts[o.id] = e[1] end
      elseif o.type == "check" then cfg.opts[o.id] = (v ~= "0" and v ~= "false")
      else cfg.opts[o.id] = tonumber(v) or o.default end
    end
  end
  return cfg
end

local function sanitize(cfg)
  cfg.seed = floor(cfg.seed or 7)
  cfg.nf = clamp(floor((cfg.nf or 128) + 0.5), 8, 512)
  cfg.ms = clamp(floor((cfg.ms or 50) + 0.5), 10, 1000)
  cfg.hz = clamp(cfg.hz or 58, 10, 90)
  cfg.sunx = clamp(cfg.sunx or 66, -20, 120)
  cfg.sunel = clamp(cfg.sunel or 9, -6, 60)
  if not optById(CAMS, cfg.cam) then cfg.cam = "still" end
  if TOOL.hidden then
    if not optById(TOOL.hidden, cfg.hidden) then cfg.hidden = "none" end
  else cfg.hidden = "none" end
  for _, o in ipairs(TOOL.options) do
    local v = cfg.opts[o.id]
    if o.type == "combo" then
      if not optById(o.options, v) then cfg.opts[o.id] = o.default end
    elseif o.type == "slider" then
      cfg.opts[o.id] = clamp(tonumber(v) or o.default, o.min, o.max)
    elseif o.type == "check" then cfg.opts[o.id] = v and true or false end
  end
end

-- --------------------------------------------------------------------------
--  render job
-- --------------------------------------------------------------------------
local function newJob(cfg, params, spr)
  local quiet = app.isUIAvailable and not params.verbose
  local logf = function(msg) if not quiet then print(msg) end end
  local W, H
  local useSprite = (cfg.target == "layer") and spr ~= nil
  if spr then W, H = spr.width, spr.height
  else W, H = cfg.sizeW or 540, cfg.sizeH or 540 end
  if cfg.target == "new" and cfg.sizeW and not spr then W, H = cfg.sizeW, cfg.sizeH end
  local anim = (cfg.mode == "anim")
  local NF = anim and cfg.nf or 1
  local sc = { mood = cfg.mood, hz = cfg.hz, sunx = cfg.sunx, sunel = cfg.sunel, cam = cfg.cam,
               nf = cfg.nf, ms = cfg.ms, twin = cfg.twin or 0 }
  if TOOL.setsTwin then sc.twin = TOOL.setsTwin(cfg) and 1 or sc.twin end
  local S = makeScene(W, H, sc, cfg.nf, cfg.seed)
  S.anim = anim
  S.camMode = anim and cfg.cam or "still"
  S.glide = (S.camMode == "glide") and 1 or ((S.camMode == "glide2") and 2 or 0)
  S.hidden = cfg.hidden
  S.nowrap = params.nowrap ~= nil
  local srcFrames = spr and #spr.frames or 0
  local depthLayer = findDepthLayer(spr)
  local bd = nil
  local compCache = {}
  local function srcFrameNo(f) return (f % max(1, srcFrames)) + 1 end
  local ctx = { S = S, O = cfg.opts, cfg = cfg, W = W, H = H, anim = anim, nf = cfg.nf, log = logf,
                hasSprite = spr ~= nil, hasDepth = depthLayer ~= nil }
  -- composite of the sprite (visible layers) under the new layer, for frame f
  function ctx.getCompImage(f)
    if spr then
      local fr = srcFrameNo(f)
      local img = Image(W, H, ColorMode.RGB)
      img:drawSprite(spr, fr)
      return img, fr
    end
    if not bd then
      bd = Image(W, H, ColorMode.RGB)
      bd.bytes = packRows(backdrop(S), W, H)
    end
    return bd, 1
  end
  function ctx.getComp(f)
    local img, fr = ctx.getCompImage(f)
    if compCache.fr == fr and compCache.P then return compCache.P end
    local P = unpackBytes(img.bytes, W, H)
    -- the composite may contain transparent pixels: fill them from the backdrop
    local hole = false
    for i = 1, W * H do if (P[i] >> 24) < 255 then hole = true; break end end
    if hole then
      local B = backdrop(S)
      for i = 1, W * H do
        local v = P[i]
        local a = v >> 24
        if a < 255 then
          local b = B[i]
          if a == 0 then P[i] = b
          else
            local t = a / 255
            local r = (v & 255) * t + (b & 255) * (1 - t)
            local g = ((v >> 8) & 255) * t + ((b >> 8) & 255) * (1 - t)
            local bb = ((v >> 16) & 255) * t + ((b >> 16) & 255) * (1 - t)
            P[i] = floor(r + 0.5) | (floor(g + 0.5) << 8) | (floor(bb + 0.5) << 16) | 0xFF000000
          end
        end
      end
    end
    compCache.fr = fr; compCache.P = P
    return P
  end
  local depthCache = {}
  function ctx.getDepth(f)
    if not depthLayer then return nil end
    local fr = srcFrameNo(f)
    if not depthLayer:cel(fr) then fr = 1 end
    if depthCache.fr == fr then return depthCache.D end
    local D = readDepth(spr, depthLayer, fr, W, H)
    depthCache.fr = fr; depthCache.D = D
    return D
  end
  ctx.depthPerFrame = false
  if depthLayer and srcFrames > 1 then
    for fr = 2, srcFrames do if depthLayer:cel(fr) then ctx.depthPerFrame = true; break end end
  end

  logf(string.format("%s: %dx%d, %s, seed %d, mood %s%s", TOOL.title, W, H,
    anim and (NF .. " frames") or "still", cfg.seed, S.mood.name, anim and (", camera " .. S.camMode) or ""))
  local t0 = os.clock()
  local R = TOOL.build(ctx)
  logf(string.format("%s: set-up %.2fs", TOOL.title, os.clock() - t0))
  local blendMode = (TOOL.blend == "screen") and BlendMode.SCREEN or BlendMode.NORMAL
  local layers, results, depths = {}, {}, {}
  local dumpFile = params.dump and io.open(params.dump, "wb") or nil
  local job = { NF = NF, W = W, H = H, t0 = t0, w0 = os.time(), logf = logf, ctx = ctx }

  -- render frame f (0-based): returns layer image and the flattened result image
  function job.renderFrame(f)
    local fw = f
    if not S.nowrap then fw = f % cfg.nf end
    local L, DZ = R.frame(fw, fw / cfg.nf)
    if cfg.retro then
      local o = {}
      for k, v in pairs(RETRO_PRESET) do o[k] = v end
      o.seed = cfg.seed
      L = retroApply(L, W, H, f % cfg.nf, o)
    end
    local limg = Image(W, H, ColorMode.RGB)
    limg.bytes = packRows(L, W, H)
    local cimg = ctx.getCompImage(f)
    local res
    if TOOL.placeBottom and spr then
      -- the backdrop goes under the existing layers (just above a Background layer, see finish):
      -- flatten every other visible layer, bottom-up, over it
      res = Image(limg)
      local fr = srcFrameNo(f)
      local function over(ls, gop)
        for _, l in ipairs(ls) do
          if l.isVisible and not l.isBackground then
            local op = floor((l.opacity or 255) * gop / 255 + 0.5)
            if l.isGroup then over(l.layers, op)
            elseif l.isImage then
              local c = l:cel(fr)
              if c then res:drawImage(c.image, c.position, floor(op * (c.opacity or 255) / 255 + 0.5), l.blendMode) end
            end
          end
        end
      end
      over(spr.layers, 255)
    else
      res = Image(cimg)
      res:drawImage(limg, Point(0, 0), 255, blendMode)
    end
    -- depth merge
    local Dm = nil
    if DZ then
      local D0 = ctx.getDepth(f)
      Dm = {}
      for i = 1, W * H do
        local z = DZ[i]
        local d = D0 and D0[i] or 255
        if z then
          local e = encDepth(z)
          if e < d then d = e end
        end
        Dm[i] = d
      end
    end
    return limg, res, Dm
  end

  -- keep only what finish() needs (memory: 1080x1080 x 128 frames)
  local staticDepth = R.depthStatic and not ctx.depthPerFrame
  function job.step(i)
    local limg, res, Dm = job.renderFrame(i)
    if useSprite then layers[i + 1] = limg else results[i + 1] = res end
    if Dm and (not staticDepth or i == 0) then depths[i + 1] = depthImage(Dm, W, H) end
    if dumpFile then dumpFile:write(res.bytes) end
  end

  function job.finish()
    if dumpFile then dumpFile:close() end
    local sp = spr
    local hasDepthOut = depths[1] ~= nil
    local newSprite = not useSprite
    if newSprite then
      sp = Sprite(W, H, ColorMode.RGB)          -- created outside any transaction
    end
    local name = TOOL.layerName
    app.transaction("3D Hub: " .. TOOL.title, function()
      local total = newSprite and NF or max(#sp.frames, NF)
      if not newSprite and #sp.frames < total then
        -- extend the sprite: new frames repeat the existing frames cyclically
        local n0 = #sp.frames
        local srcLayers = {}
        local function collect(ls)
          for _, l in ipairs(ls) do
            if l.isGroup then collect(l.layers) elseif l.isImage then srcLayers[#srcLayers + 1] = l end
          end
        end
        collect(sp.layers)
        for k = n0 + 1, total do
          sp:newEmptyFrame(k)
          local from = ((k - 1) % n0) + 1
          sp.frames[k].duration = sp.frames[from].duration
          for _, l in ipairs(srcLayers) do
            local c = l:cel(from)
            if c then sp:newCel(l, k, c.image, c.position) end
          end
        end
      end
      while #sp.frames < total do sp:newEmptyFrame(#sp.frames + 1) end
      local layer
      if newSprite then
        layer = sp.layers[1]
        layer.name = TOOL.title .. " (3D Hub)"
      else
        layer = sp:newLayer()
        layer.name = name
        layer.blendMode = blendMode
        -- an opaque backdrop (Sky Lab) added after other layers goes to the bottom, so it never covers the scene
        if TOOL.placeBottom then layer.stackIndex = (sp.backgroundLayer and 2 or 1) end
      end
      for k = 1, total do
        local src = newSprite and results or layers
        local img = src[((k - 1) % NF) + 1]
        if newSprite then
          sp:newCel(layer, k, img, Point(0, 0))
        else
          local rc = img:shrinkBounds()
          if rc and not rc.isEmpty then
            if rc.x == 0 and rc.y == 0 and rc.width == W and rc.height == H then
              sp:newCel(layer, k, img, Point(0, 0))
            else
              sp:newCel(layer, k, Image(img, rc), Point(rc.x, rc.y))
            end
          end
        end
        if anim and (newSprite or srcFrames <= 1 or k > srcFrames) then sp.frames[k].duration = cfg.ms / 1000 end
      end
      -- depth layer (hidden): merged scene depth for later tools
      if hasDepthOut or (newSprite and ctx.hasDepth) then
        local dl = findDepthLayer(sp)
        if not dl then
          dl = sp:newLayer()
          dl.name = DEPTH_LAYER
          dl.isVisible = false
        end
        local static = staticDepth
        for k = 1, (static and 1 or total) do
          local img = depths[((k - 1) % NF) + 1]
          if not img then
            local D0 = ctx.getDepth(k - 1)
            if D0 then img = depthImage(D0, W, H) end
          end
          if img then
            local c = dl:cel(k)
            if c then c.image = img; c.position = Point(0, 0) else sp:newCel(dl, k, img, Point(0, 0)) end
          end
        end
        if static then
          for k = 2, #sp.frames do if dl:cel(k) then sp:deleteCel(dl, k) end end
        end
      end
      sp.data = sceneFormat(S.sc, sp.data)
    end)
    if newSprite then sp.filename = TOOL.layerName:gsub(" ", "_") .. "_3D" end
    app.sprite = sp
    pcall(function() app.frame = sp.frames[1] end)
    logf(string.format("%s: done, %d frame(s) in %.1fs.", TOOL.title, NF, os.clock() - t0))
    if params.save then sp:saveAs(params.save) end
    return sp
  end
  return job
end

-- --------------------------------------------------------------------------
--  entry points
-- --------------------------------------------------------------------------
local params = app.params or {}
if TOOL_NO_MAIN then return end          -- (hub thumbnail generator loads tools as libraries)

local function parseFrames(s)
  local t = {}
  for n in string.gmatch(s, "[^,]+") do t[#t + 1] = tonumber(n) end
  return t
end

local function runHeadless()
  local spr = app.sprite
  if spr and spr.colorMode ~= ColorMode.RGB then
    if params.convert then
      app.command.ChangePixelFormat { format = "rgb" }
      print(TOOL.title .. ": converted the active sprite to RGB.")
    else
      print(TOOL.title .. ": the active sprite is not RGB; rendering to a new sprite instead (convert=1 converts it).")
      spr = nil
    end
  end
  local cfg = defaultCfg(spr, params)
  if not spr then cfg.target = "new" end
  sanitize(cfg)
  if params.frames then
    -- test mode: only these frames, to PNG files (frame_ = flattened result, layer_ = the layer)
    local job = newJob(cfg, params, (cfg.target == "layer" or params.usecomp) and spr or spr)
    for _, f in ipairs(parseFrames(params.frames)) do
      local t1 = os.clock()
      local limg, res = job.renderFrame(f)
      res:saveAs(string.format("%s/frame_%03d.png", params.outdir or ".", f))
      if params.layers then limg:saveAs(string.format("%s/layer_%03d.png", params.outdir or ".", f)) end
      print(string.format("frame %d rendered in %.2fs", f, os.clock() - t1))
    end
    return
  end
  local job = newJob(cfg, params, spr)
  for i = 0, job.NF - 1 do
    job.step(i)
    if i % 16 == 0 or i == job.NF - 1 then
      job.logf(string.format("Frame %d / %d   (%.0fs elapsed)", i + 1, job.NF, os.clock() - job.t0))
    end
  end
  job.finish()
end

local function runDialog()
  local spr = app.sprite
  if spr and spr.colorMode ~= ColorMode.RGB then
    local r = app.alert { title = TOOL.title,
      text = { "The active sprite is in " .. ((spr.colorMode == ColorMode.INDEXED) and "Indexed" or
        ((spr.colorMode == ColorMode.GRAY) and "Grayscale" or "Tilemap")) .. " colour mode.",
        "3D Hub tools render true colour (RGB)." },
      buttons = { "Convert it to RGB", "Use a new sprite", "Cancel" } }
    if r == 1 then
      app.command.ChangePixelFormat { format = "rgb" }
      spr = app.sprite
    elseif r == 2 then spr = nil
    else return end
  end
  local cfg = defaultCfg(spr, params)
  sanitize(cfg)
  local hasSprite = spr ~= nil
  local tgtLayer = hasSprite and ("Own layer in this sprite (" .. spr.width .. "x" .. spr.height .. ")") or nil
  local tgtNew = "New sprite"
  local sizeOpts = {}
  for _, s in ipairs(SIZES) do sizeOpts[#sizeOpts + 1] = s[1] end
  local frameOpts = {}
  for _, v in ipairs(FRAMECHOICES) do frameOpts[#frameOpts + 1] = tostring(v) end
  if not optById({ { tostring(cfg.nf) } }, tostring(cfg.nf)) then end
  local nfFound = false
  for _, v in ipairs(FRAMECHOICES) do if v == cfg.nf then nfFound = true end end
  if not nfFound then table.insert(frameOpts, 1, tostring(cfg.nf)) end
  local camOpts = {}
  for _, c in ipairs(CAMS) do camOpts[#camOpts + 1] = c[2] end

  local dlg = Dialog { title = TOOL.title .. "  -  3D Hub" }
  for _, line in ipairs(TOOL.blurb) do dlg:label { text = line }; dlg:newrow() end
  dlg:combobox { id = "mode", label = "Still / Animate", option = (cfg.mode == "anim") and "Animate (seamless loop)" or "Still image",
                 options = { "Still image", "Animate (seamless loop)" },
                 onchange = function()
                   local a = dlg.data.mode ~= "Still image"
                   dlg:modify { id = "nf", enabled = a }; dlg:modify { id = "ms", enabled = a }
                   if TOOL.usesCam then dlg:modify { id = "cam", enabled = a } end
                 end }
  dlg:number { id = "seed", label = "Seed", text = tostring(cfg.seed), decimals = 0 }
  dlg:button { id = "dice", text = "Roll dice", onclick = function()
    math.randomseed(os.time() + floor(os.clock() * 1000))
    dlg:modify { id = "seed", text = tostring(math.random(1, 99999)) }
  end }
  -- two tabs keep the dialog short enough for a 1080p screen at 200% scaling
  dlg:tab { id = "t_tool", text = TOOL.title }
  for _, o in ipairs(TOOL.options) do
    local lab = o.label
    if o.type == "combo" then
      local labels = {}
      for _, e in ipairs(o.options) do labels[#labels + 1] = e[2] end
      dlg:combobox { id = "o_" .. o.id, label = lab, option = optById(o.options, cfg.opts[o.id])[2], options = labels }
    elseif o.type == "slider" then
      dlg:slider { id = "o_" .. o.id, label = lab, min = o.min, max = o.max, value = floor(cfg.opts[o.id] + 0.5) }
    elseif o.type == "check" then
      dlg:check { id = "o_" .. o.id, label = lab, text = o.text or "", selected = cfg.opts[o.id] }
    end
    if o.newrow ~= false then dlg:newrow() end
  end
  if TOOL.hidden then
    local labels = {}
    for _, e in ipairs(TOOL.hidden) do labels[#labels + 1] = e[2] end
    dlg:combobox { id = "hidden", label = "Hidden imagery", option = optById(TOOL.hidden, cfg.hidden)[2], options = labels }
  end
  dlg:check { id = "retro", label = "Finish", text = "1997 retro look (banding, dither, grain)", selected = cfg.retro }
  dlg:tab { id = "t_scene", text = "Scene & output" }
  dlg:separator { text = "Output" }
  dlg:combobox { id = "target", label = "Render into", option = hasSprite and tgtLayer or tgtNew,
                 options = hasSprite and { tgtLayer, tgtNew } or { tgtNew },
                 onchange = function() dlg:modify { id = "size", enabled = (dlg.data.target == tgtNew) } end }
  dlg:combobox { id = "size", label = "New sprite size", option = SIZES[1][1], options = sizeOpts,
                 enabled = not hasSprite }
  dlg:combobox { id = "nf", label = "Frames / ms", option = tostring(cfg.nf), options = frameOpts, enabled = cfg.mode == "anim" }
  dlg:slider { id = "ms", min = 20, max = 120, value = cfg.ms, enabled = cfg.mode == "anim" }
  dlg:separator { text = cfg.sceneFound and "Scene (read from this sprite)" or "Scene (shared by all 3D Hub tools)" }
  dlg:combobox { id = "mood", label = "Mood", option = moodByName(cfg.mood).name, options = MOOD_NAMES }
  dlg:slider { id = "hz", label = "Horizon height %", min = 15, max = 85, value = floor(cfg.hz + 0.5) }
  dlg:slider { id = "sunx", label = "Sun across % / height", min = 0, max = 100, value = floor(clamp(cfg.sunx, 0, 100) + 0.5) }
  dlg:slider { id = "sunel", min = -4, max = 45, value = floor(cfg.sunel + 0.5) }
  if TOOL.usesCam then
    dlg:combobox { id = "cam", label = "Camera (animate)", option = optById(CAMS, cfg.cam)[2], options = camOpts,
                   enabled = cfg.mode == "anim" }
  end
  dlg:endtabs { id = "tabs", selected = "t_tool" }
  dlg:label { text = TOOL.timeHint }
  dlg:button { id = "ok", text = "Render", focus = true }
  dlg:button { id = "cancel", text = "Cancel" }
  dlg:show()
  local d = dlg.data
  if not d.ok then return end
  cfg.target = (hasSprite and d.target == tgtLayer) and "layer" or "new"
  for _, s in ipairs(SIZES) do if s[1] == d.size then cfg.sizeW, cfg.sizeH = s[2], s[3] end end
  cfg.mode = (d.mode == "Still image") and "still" or "anim"
  cfg.nf = tonumber(d.nf) or 128
  cfg.ms = d.ms
  cfg.mood = moodByName(d.mood).id
  cfg.hz, cfg.sunx, cfg.sunel = d.hz, d.sunx, d.sunel
  if TOOL.usesCam then for _, c in ipairs(CAMS) do if c[2] == d.cam then cfg.cam = c[1] end end end
  cfg.seed = floor(tonumber(d.seed) or 7)
  for _, o in ipairs(TOOL.options) do
    local v = d["o_" .. o.id]
    if o.type == "combo" then cfg.opts[o.id] = optById(o.options, v)[1]
    elseif o.type == "slider" then cfg.opts[o.id] = v
    else cfg.opts[o.id] = v and true or false end
  end
  if TOOL.hidden then cfg.hidden = optById(TOOL.hidden, d.hidden)[1] end
  cfg.retro = d.retro
  sanitize(cfg)
  local target = cfg.target
  local spr2 = (target == "layer") and spr or spr     -- new sprite still reads the active sprite as its base
  if target == "new" and spr then
    -- a new sprite keeps the size of the scene it is built from
    cfg.sizeW, cfg.sizeH = spr.width, spr.height
  end

  local prog = Dialog { title = TOOL.title .. " - rendering" }
  prog:label { id = "msg", text = "Setting up the scene..." }
  prog:newrow()
  prog:slider { id = "bar", min = 0, max = (cfg.mode == "anim") and cfg.nf or 1, value = 0, enabled = false }
  prog:newrow()
  local stop = false
  prog:button { id = "stop", text = "Cancel", onclick = function() stop = true end }
  prog:show { wait = false }
  app.refresh()

  local job, i = nil, 0
  local timer
  timer = Timer {
    interval = 0.02,
    ontick = function()
      if stop then timer:stop(); prog:close(); return end
      if not job then
        local ok, err = xpcall(function() job = newJob(cfg, params, spr2) end,
          function(e) return tostring(e) .. "\n" .. debug.traceback("", 2) end)
        if not ok then
          timer:stop(); prog:close()
          app.alert { title = TOOL.title, text = { "Could not set up the render:", tostring(err):sub(1, 300) } }
          return
        end
        prog:modify { id = "msg", text = "Frame 1 / " .. job.NF }
        return
      end
      if i < job.NF then
        local ok, err = xpcall(function() job.step(i) end,
          function(e) return tostring(e) .. "\n" .. debug.traceback("", 2) end)
        if not ok then
          timer:stop(); prog:close()
          app.alert { title = TOOL.title, text = { "Render error:", tostring(err):sub(1, 300) } }
          return
        end
        i = i + 1
        prog:modify { id = "msg", text = string.format("Frame %d / %d   (%.0f s)", i, job.NF, os.clock() - job.t0) }
        prog:modify { id = "bar", value = i }
      else
        timer:stop()
        local tRender, wRender = os.clock() - job.t0, os.time() - job.w0
        prog:modify { id = "msg", text = "Placing the frames..." }
        local ok, err = xpcall(job.finish, function(e) return tostring(e) .. "\n" .. debug.traceback("", 2) end)
        local wPlaced = os.time() - job.w0
        prog:close()
        if not ok then
          app.alert { title = TOOL.title, text = { "Could not place the frames:", tostring(err):sub(1, 300) } }
          return
        end
        app.refresh()
        if params.autoexit then
          local fh = io.open(params.autoexit, "w")
          if fh then fh:write(string.format("done %d frames, %d layers; render %.1f s cpu / %d s wall (Render -> placed: %d s wall)\n",
            #app.sprite.frames, #app.sprite.layers, tRender, wRender, wPlaced)); fh:close() end
          if not params.keepopen then app.exit() end
        end
      end
    end
  }
  timer:start()
end

if not app.isUIAvailable then
  runHeadless()
else
  runDialog()
end
