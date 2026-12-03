// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/core/synthetic_scene.hpp"

#include <algorithm>
#include <cmath>

namespace cynfi {

namespace {

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(float s, const Vec3& a) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length3(const Vec3& a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3 normalize3(const Vec3& a) noexcept {
    const float l = length3(a);
    return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 0.0f, 1.0f};
}
inline Vec3 reflect3(const Vec3& v, const Vec3& n) noexcept {
    return v - (2.0f * dot3(v, n)) * n;
}

struct Camera {
    Vec3 pos;
    Vec3 right;
    Vec3 up;
    Vec3 forward;
    float tanHalfFovY;
    float aspect;
};

Camera makeCamera(float t, uint32_t W, uint32_t H, bool altScene) noexcept {
    Camera c{};
    c.aspect = static_cast<float>(W) / static_cast<float>(H);
    c.tanHalfFovY = 0.48f; // ~51 deg vertical FOV

    if (!altScene) {
        // Smooth panning + mild dolly creating real background motion & screen-border disocclusions
        c.pos = {0.14f * t, 0.55f + 0.02f * std::sin(t * 0.7f), -4.2f + 0.04f * t};
        const Vec3 target = {0.06f * t, 0.15f, 1.5f};
        c.forward = normalize3(target - c.pos);
    } else {
        // Completely different angle & room for hard scene cut test
        c.pos = {-3.5f, 2.2f, -1.5f};
        const Vec3 target = {2.0f, -0.5f, 3.0f};
        c.forward = normalize3(target - c.pos);
    }
    c.right = normalize3(cross3({0.0f, 1.0f, 0.0f}, c.forward));
    c.up = cross3(c.forward, c.right);
    return c;
}

// Project a 3D world point to pixel coordinates (x, y) in camera c
Float2 projectWorld(const Camera& c, const Vec3& p, uint32_t W, uint32_t H) noexcept {
    const Vec3 d = p - c.pos;
    const float vz = std::max(dot3(d, c.forward), 1e-3f);
    const float vx = dot3(d, c.right);
    const float vy = dot3(d, c.up);
    const float ndcX = vx / (vz * c.tanHalfFovY * c.aspect);
    const float ndcY = vy / (vz * c.tanHalfFovY);
    const float px = (ndcX * 0.5f + 0.5f) * static_cast<float>(W) - 0.5f;
    const float py = (0.5f - ndcY * 0.5f) * static_cast<float>(H) - 0.5f;
    return {px, py};
}

// Analytical scene elements at continuous time t
struct SceneState {
    Vec3 fgBoxCenter;
    Vec3 fgBoxHalf;
    Vec3 glossySphereCenter;
    float glossySphereRadius;
    Vec3 lightPos;
    Vec3 orbPos;
    float orbRadius;
};

SceneState evalSceneState(float t) noexcept {
    SceneState s{};
    // Fast moving foreground box creating strong disocclusions
    s.fgBoxCenter = {-1.15f + 0.42f * t, 0.05f + 0.06f * std::sin(t * 1.1f), -0.85f};
    s.fgBoxHalf   = {0.42f, 0.55f, 0.28f};

    // Glossy reflective sphere in midground
    s.glossySphereCenter = {1.05f - 0.06f * t, -0.05f, 0.45f};
    s.glossySphereRadius = 0.72f;

    // Orbiting dynamic overhead light (casts fast moving shadow across static floor & back wall!)
    s.lightPos = {-1.8f + 0.95f * t, 3.1f, -2.1f + 0.35f * std::sin(t * 0.8f)};

    // Bright colored orb moving behind/around the camera so its reflection slides rapidly on the glossy sphere!
    s.orbPos = {2.2f - 1.15f * t, 1.05f + 0.35f * std::cos(t * 1.2f), -1.6f};
    s.orbRadius = 0.52f;
    return s;
}

bool intersectAabb(const Vec3& ro, const Vec3& rd, const Vec3& bMin, const Vec3& bMax,
                   float& outT, Vec3& outN) noexcept {
    float tmin = 1e-4f;
    float tmax = 1e30f;
    int hitAxis = -1;
    float hitSign = 1.0f;

    const float roA[3] = {ro.x, ro.y, ro.z};
    const float rdA[3] = {rd.x, rd.y, rd.z};
    const float mnA[3] = {bMin.x, bMin.y, bMin.z};
    const float mxA[3] = {bMax.x, bMax.y, bMax.z};

    for (int i = 0; i < 3; ++i) {
        if (std::fabs(rdA[i]) < 1e-7f) {
            if (roA[i] < mnA[i] || roA[i] > mxA[i]) return false;
        } else {
            const float invD = 1.0f / rdA[i];
            float t0 = (mnA[i] - roA[i]) * invD;
            float t1 = (mxA[i] - roA[i]) * invD;
            float s = -1.0f;
            if (t0 > t1) { std::swap(t0, t1); s = 1.0f; }
            if (t0 > tmin) {
                tmin = t0;
                hitAxis = i;
                hitSign = s;
            }
            tmax = std::min(tmax, t1);
            if (tmin > tmax) return false;
        }
    }
    if (hitAxis < 0) return false;
    outT = tmin;
    outN = {hitAxis == 0 ? hitSign : 0.0f,
            hitAxis == 1 ? hitSign : 0.0f,
            hitAxis == 2 ? hitSign : 0.0f};
    return true;
}

bool intersectSphere(const Vec3& ro, const Vec3& rd, const Vec3& center, float r,
                     float& outT, Vec3& outN) noexcept {
    const Vec3 oc = ro - center;
    const float b = dot3(oc, rd);
    const float c = dot3(oc, oc) - r * r;
    const float disc = b * b - c;
    if (disc < 0.0f) return false;
    const float sd = std::sqrt(disc);
    float t = -b - sd;
    if (t < 1e-4f) {
        t = -b + sd;
        if (t < 1e-4f) return false;
    }
    outT = t;
    outN = normalize3((ro + rd * t) - center);
    return true;
}

// Smooth band-limited high-frequency procedural albedo for room walls/floor
// (crisp pattern without severe 1-spp Nyquist moire at low resolutions)
Vec3 evalRoomAlbedo(int hitKind, const Vec3& p, bool altScene) noexcept {
    if (altScene) {
        const float s = 0.5f + 0.5f * std::sin(p.x * 3.0f) * std::cos(p.z * 3.0f);
        return {0.95f, 0.82f + 0.14f * s, 0.72f + 0.18f * (1.0f - s)};
    }
    if (hitKind == 1) { // Floor (y = -0.8) - subtle stone tiles so dynamic moving cast shadow stands out cleanly
        const float sx = std::sin(p.x * 4.5f);
        const float sz = std::sin(p.z * 4.5f);
        const float chk = std::clamp(0.5f + 1.5f * sx * sz, 0.0f, 1.0f);
        return {
            0.54f + 0.16f * chk,
            0.56f + 0.14f * chk,
            0.58f + 0.12f * chk
        };
    }
    // Back wall (z = 2.6) - band-limited architectural brick/tile pattern
    const float bx = p.x * 2.2f;
    const float by = p.y * 2.6f;
    const int row = static_cast<int>(std::floor(by));
    const float fx = bx + (row & 1 ? 0.5f : 0.0f);
    const float gx = fx - std::floor(fx);
    const float gy = by - std::floor(by);
    const float mx = std::clamp((std::min(gx, 1.0f - gx) - 0.04f) * 14.0f, 0.0f, 1.0f);
    const float my = std::clamp((std::min(gy, 1.0f - gy) - 0.05f) * 14.0f, 0.0f, 1.0f);
    const float brick = mx * my;
    const float tint = 0.07f * std::sin(std::floor(fx) * 3.7f + static_cast<float>(row) * 1.9f);
    const Vec3 brickCol = {0.58f + tint, 0.36f + tint * 0.5f, 0.28f - tint * 0.5f};
    const Vec3 mortarCol = {0.72f, 0.70f, 0.66f};
    return mortarCol * (1.0f - brick) + brickCol * brick;
}

Vec3 shadeEnvRay(const Vec3& ro, const Vec3& rd, const SceneState& st, bool altScene) noexcept {
    // Check bright colorful moving orb first (creates strong sliding reflection on glossy sphere!)
    float tOrb = 0.0f;
    Vec3 nOrb{};
    if (intersectSphere(ro, rd, st.orbPos, st.orbRadius, tOrb, nOrb)) {
        const float rim = std::clamp(std::fabs(dot3(nOrb, rd)), 0.0f, 1.0f);
        return {0.98f * rim + 0.15f, 0.85f * rim + 0.05f, 0.20f + 0.6f * (1.0f - rim)};
    }
    // Floor reflection
    if (rd.y < -1e-4f) {
        const float tf = (-0.8f - ro.y) / rd.y;
        if (tf > 0.0f && tf < 25.0f) {
            return evalRoomAlbedo(1, ro + rd * tf, altScene) * 0.85f;
        }
    }
    // Back wall reflection
    if (rd.z > 1e-4f) {
        const float tw = (2.6f - ro.z) / rd.z;
        if (tw > 0.0f && tw < 25.0f) {
            return evalRoomAlbedo(2, ro + rd * tw, altScene) * 0.85f;
        }
    }
    // Sky gradient
    const float u = std::clamp(0.5f * rd.y + 0.5f, 0.0f, 1.0f);
    return altScene ? Vec3{0.96f, 0.92f, 0.84f}
                    : Vec3{0.18f + 0.25f * u, 0.32f + 0.35f * u, 0.55f + 0.35f * u};
}

} // namespace

SyntheticFrameData renderSyntheticScene3D(float time, const SyntheticSceneConfig& cfg) {
    SyntheticFrameData out{};
    out.width = cfg.width;
    out.height = cfg.height;
    out.time = time;

    const uint32_t W = cfg.width;
    const uint32_t H = cfg.height;
    const size_t N = static_cast<size_t>(W) * H;

    out.color.resize(N);
    out.depth.resize(N);
    out.mvToNext.resize(N);
    out.mvToPrev.resize(N);
    out.uiOverlay.assign(N, {0.0f, 0.0f, 0.0f, 0.0f});
    out.shadowReflMask.assign(N, 0u);
    out.foregroundMask.assign(N, 0u);

    const Camera camCur  = makeCamera(time, W, H, cfg.sceneCutAlt);
    const Camera camNext = makeCamera(time + cfg.frameDt, W, H, cfg.sceneCutAlt);
    const Camera camPrev = makeCamera(time - cfg.frameDt, W, H, cfg.sceneCutAlt);

    const SceneState stCur  = evalSceneState(time);
    const SceneState stNext = evalSceneState(time + cfg.frameDt);
    const SceneState stPrev = evalSceneState(time - cfg.frameDt);

    const Vec3 boxMin = stCur.fgBoxCenter - stCur.fgBoxHalf;
    const Vec3 boxMax = stCur.fgBoxCenter + stCur.fgBoxHalf;
    constexpr float kMaxDepthDist = 14.0f;

    cynnl::parallelFor(H, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            const float ndcY = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(H);
            for (uint32_t x = 0; x < W; ++x) {
                const float ndcX = 2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(W) - 1.0f;
                const size_t idx = static_cast<size_t>(y) * W + x;

                const Vec3 rd = normalize3(camCur.forward +
                                           camCur.right * (ndcX * camCur.tanHalfFovY * camCur.aspect) +
                                           camCur.up * (ndcY * camCur.tanHalfFovY));

                float bestT = 1e30f;
                int hitObj = 0; // 0=sky, 1=floor, 2=wall, 3=fgBox, 4=glossySphere
                Vec3 hitN{0.0f, 1.0f, 0.0f};

                // Floor (y = -0.8)
                if (rd.y < -1e-5f) {
                    const float tf = (-0.8f - camCur.pos.y) / rd.y;
                    if (tf > 1e-3f && tf < bestT) {
                        bestT = tf; hitObj = 1; hitN = {0.0f, 1.0f, 0.0f};
                    }
                }
                // Back wall (z = 2.6)
                if (rd.z > 1e-5f) {
                    const float tw = (2.6f - camCur.pos.z) / rd.z;
                    if (tw > 1e-3f && tw < bestT) {
                        bestT = tw; hitObj = 2; hitN = {0.0f, 0.0f, -1.0f};
                    }
                }
                // Foreground fast moving box
                {
                    float tb = 0.0f; Vec3 nb{};
                    if (intersectAabb(camCur.pos, rd, boxMin, boxMax, tb, nb) && tb < bestT) {
                        bestT = tb; hitObj = 3; hitN = nb;
                    }
                }
                // Glossy reflective sphere
                {
                    float ts = 0.0f; Vec3 ns{};
                    if (intersectSphere(camCur.pos, rd, stCur.glossySphereCenter, stCur.glossySphereRadius, ts, ns) && ts < bestT) {
                        bestT = ts; hitObj = 4; hitN = ns;
                    }
                }

                Vec3 col{};
                Vec3 pCur{}, pNext{}, pPrev{};
                float linearZ = 1.0f;

                if (hitObj == 0) {
                    col = shadeEnvRay(camCur.pos, rd, stCur, cfg.sceneCutAlt);
                    pCur = camCur.pos + rd * kMaxDepthDist;
                    pNext = pCur;
                    pPrev = pCur;
                    linearZ = 1.0f;
                } else {
                    pCur = camCur.pos + rd * bestT;
                    linearZ = std::clamp(dot3(pCur - camCur.pos, camCur.forward) / kMaxDepthDist, 0.01f, 0.99f);

                    // Compute exact geometric position at t+dt and t-dt for true geometric MVs!
                    if (hitObj == 3) {
                        const Vec3 local = pCur - stCur.fgBoxCenter;
                        pNext = stNext.fgBoxCenter + local;
                        pPrev = stPrev.fgBoxCenter + local;
                        out.foregroundMask[idx] = 1u;
                    } else if (hitObj == 4) {
                        const Vec3 local = pCur - stCur.glossySphereCenter;
                        pNext = stNext.glossySphereCenter + local;
                        pPrev = stPrev.glossySphereCenter + local;
                    } else {
                        pNext = pCur;
                        pPrev = pCur;
                    }

                    const Vec3 toL = stCur.lightPos - pCur;
                    const float distL = length3(toL);
                    const Vec3 lDir = toL * (1.0f / std::max(distL, 1e-5f));
                    const float ndl = std::max(0.0f, dot3(hitN, lDir));

                    // Dynamic cast shadow test against moving foreground box AND orbiting light!
                    float shadow = 1.0f;
                    if (hitObj == 1 || hitObj == 2) {
                        float tSh = 0.0f; Vec3 nSh{};
                        const Vec3 shOrig = pCur + hitN * 2e-3f;
                        if (intersectAabb(shOrig, lDir, boxMin, boxMax, tSh, nSh) && tSh < distL) {
                            shadow = 0.20f;
                            out.shadowReflMask[idx] = 1u;
                        }
                    }

                    if (hitObj == 1 || hitObj == 2) {
                        const Vec3 alb = evalRoomAlbedo(hitObj, pCur, cfg.sceneCutAlt);
                        const float diff = 0.22f + 0.78f * ndl * shadow;
                        col = alb * diff;
                    } else if (hitObj == 3) {
                        // Crisp high-contrast stripes on moving foreground box
                        const Vec3 loc = pCur - stCur.fgBoxCenter;
                        const float stripe = 0.5f + 0.5f * std::sin((loc.x + loc.y) * 18.0f);
                        const Vec3 alb = cfg.sceneCutAlt
                            ? Vec3{0.2f, 0.85f, 0.45f}
                            : Vec3{0.18f + 0.72f * stripe, 0.35f + 0.45f * (1.0f - stripe), 0.85f - 0.55f * stripe};
                        col = alb * (0.28f + 0.72f * ndl);
                    } else { // hitObj == 4: Glossy reflective sphere!
                        out.shadowReflMask[idx] = 1u;
                        const Vec3 reflDir = normalize3(reflect3(rd, hitN));
                        const Vec3 reflCol = shadeEnvRay(pCur + hitN * 2e-3f, reflDir, stCur, cfg.sceneCutAlt);
                        const Vec3 baseAlb = {0.16f, 0.20f, 0.26f};
                        const float fresnel = 0.35f + 0.65f * std::pow(1.0f - std::max(0.0f, dot3(hitN, rd * -1.0f)), 3.0f);
                        const Vec3 halfV = normalize3(lDir - rd);
                        const float spec = std::pow(std::max(0.0f, dot3(hitN, halfV)), 48.0f);
                        col = baseAlb * (0.25f + 0.75f * ndl) * (1.0f - fresnel) + reflCol * fresnel + Vec3{spec, spec, spec} * 0.7f;
                    }
                }

                const Float2 projNext = projectWorld(camNext, pNext, W, H);
                const Float2 projPrev = projectWorld(camPrev, pPrev, W, H);

                out.color[idx] = {
                    std::clamp(col.x, 0.0f, 1.0f),
                    std::clamp(col.y, 0.0f, 1.0f),
                    std::clamp(col.z, 0.0f, 1.0f),
                    1.0f
                };
                out.depth[idx] = linearZ;
                out.mvToNext[idx] = {projNext.x - static_cast<float>(x), projNext.y - static_cast<float>(y)};
                out.mvToPrev[idx] = {projPrev.x - static_cast<float>(x), projPrev.y - static_cast<float>(y)};
            }
        }
    }, 32u);

    // Optional crisp HUD / reticle overlay (pixel-sharp, tested for zero distortion!)
    if (cfg.includeHud) {
        const int32_t cx = static_cast<int32_t>(W / 2u);
        const int32_t cy = static_cast<int32_t>(H / 2u);
        const int32_t arm = std::max(6, static_cast<int32_t>(H / 28u));

        // Center crisp green crosshair (opaque alpha = 1.0)
        for (int32_t d = -arm; d <= arm; ++d) {
            if (std::abs(d) < 2) continue;
            if (cx + d >= 0 && cx + d < static_cast<int32_t>(W)) {
                out.uiOverlay[static_cast<size_t>(cy) * W + static_cast<size_t>(cx + d)] = {0.1f, 1.0f, 0.25f, 1.0f};
            }
            if (cy + d >= 0 && cy + d < static_cast<int32_t>(H)) {
                out.uiOverlay[static_cast<size_t>(cy + d) * W + static_cast<size_t>(cx)] = {0.1f, 1.0f, 0.25f, 1.0f};
            }
        }
        // Top-left semi-transparent telemetry panel + opaque border
        const uint32_t boxW = std::min(W / 4u, 80u);
        const uint32_t boxH = std::min(H / 6u, 24u);
        for (uint32_t y = 6; y < 6 + boxH && y < H; ++y) {
            for (uint32_t x = 6; x < 6 + boxW && x < W; ++x) {
                const bool border = (x == 6 || x == 5 + boxW || y == 6 || y == 5 + boxH);
                const bool bar = (y >= 11 && y <= 14 && x >= 11 && x < 11 + (boxW * 2u) / 3u);
                if (border) {
                    out.uiOverlay[static_cast<size_t>(y) * W + x] = {0.95f, 0.95f, 0.95f, 1.0f};
                } else if (bar) {
                    out.uiOverlay[static_cast<size_t>(y) * W + x] = {0.98f, 0.55f, 0.10f, 1.0f};
                } else {
                    out.uiOverlay[static_cast<size_t>(y) * W + x] = {0.05f, 0.08f, 0.12f, 0.65f};
                }
            }
        }
    }

    return out;
}

std::vector<uint8_t> computeDisocclusionMask(const SyntheticFrameData& frame0,
                                             const SyntheticFrameData& frame1,
                                             const SyntheticFrameData& gtTarget) {
    const size_t N = static_cast<size_t>(gtTarget.width) * gtTarget.height;
    std::vector<uint8_t> mask(N, 0u);
    if (frame0.foregroundMask.size() < N || frame1.foregroundMask.size() < N || gtTarget.foregroundMask.size() < N) {
        return mask;
    }

    // Pixels that were occluded by the moving foreground in either frame0 or frame1
    // (or newly uncovered at target time) are true disocclusion pixels!
    for (size_t i = 0; i < N; ++i) {
        const bool fg0 = (frame0.foregroundMask[i] != 0u);
        const bool fg1 = (frame1.foregroundMask[i] != 0u);
        const bool fgT = (gtTarget.foregroundMask[i] != 0u);
        if ((fg0 != fg1) || (fgT != fg0) || (fgT != fg1)) {
            mask[i] = 1u;
        }
    }
    return mask;
}

} // namespace cynfi
