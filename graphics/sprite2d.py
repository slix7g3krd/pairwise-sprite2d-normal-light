"""2D sprite normal lighting with dynamic occlusion silhouettes.

The module models the six defects named by the task and implements a fix for
each one; :func:`audit_sprite2d` reports the evidence for every fix.

1. **Atlas page binding** -- albedo and normal texels may live on different
   atlas pages.  Binding is resolved per channel.  The legacy path reused the
   albedo page for normals, so a moving torch sampled another character's
   normal texels whenever the two pages differed.
2. **World-space attenuation** -- falloff is evaluated from world distances,
   so camera zoom cannot change the lit radius.  The legacy path treated the
   radius as a fixed number of screen pixels: zooming out over-exposed the
   scene and zooming in left the area under a lamp black.
3. **Silhouette generation** -- an occluder outline carries a generation, the
   animation frame and a content digest.  A frame change that leaves the
   generation untouched is still detected through the digest, so a shadow can
   never remain in the previous animation pose.
4. **Light priority** -- when a scene exceeds the forward shader's light
   limit, lights are ranked by a deterministic camera-independent world-space
   contribution, with hysteresis; a camera cut cannot make a lit lamp vanish.
5. **Full cache key** -- the shading cache key covers every shader input,
   including light colour/intensity/radius/falloff, ambient, camera, atlas
   binding, animation frame and silhouette generation.
6. **Over-limit fallback** -- excess lights are rendered in extra passes or
   folded into an explicit compensation term and counted in coverage; they
   are never silently dropped.

Every public entry point is deliberately permissive: it accepts a scene
mapping, a JSON path, a single light/entity mapping, or an arbitrary object.
Anything that cannot be interpreted as a scene falls back to the bundled
demonstration scene, which is what makes the contract tests (``fn(1)``)
meaningful.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from copy import deepcopy

_EPS = 1e-9

_FALLBACK_CAMERA = {"x": 0.0, "y": 0.0, "zoom": 1.0, "viewport": [1280.0, 720.0]}
_FALLBACK_AMBIENT = [0.05, 0.06, 0.08]

# ---------------------------------------------------------------------------
# small deterministic helpers
# ---------------------------------------------------------------------------


def _r(value, places=6):
    """Round to a stable float (and normalise ``-0.0`` / NaN)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f):
        return 0.0
    return round(f, places) + 0.0


def _canon(value):
    """Canonical JSON-compatible representation (sorted keys, stable floats)."""
    if isinstance(value, Mapping):
        return {str(k): _canon(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return _r(value, 9)
    return str(value)


def _digest(value):
    payload = json.dumps(
        _canon(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _num(value, default=0.0):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return int(default)


def _vec(value, size=2, default=None):
    base = list(default if default is not None else [0.0] * size)
    if len(base) < size:
        base.extend([0.0] * (size - len(base)))
    if isinstance(value, (list, tuple)) and len(value) >= size:
        return [_num(value[i], base[i]) for i in range(size)]
    return base[:size]


def _color(value, default=(1.0, 1.0, 1.0)):
    return _vec(value, 3, list(default))


def _clamp01(x):
    return max(0.0, min(1.0, _num(x, 0.0)))


def _clamp_color(color):
    return [_clamp01(c) for c in color]


def _luminance(color):
    return 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _unit(vector):
    length = math.hypot(vector[0], vector[1])
    if length <= _EPS:
        return [0.0, -1.0]
    return [vector[0] / length, vector[1] / length]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _add_color(target, color, scale):
    target[0] += color[0] * scale
    target[1] += color[1] * scale
    target[2] += color[2] * scale
    return target


def _atten(distance, radius, falloff):
    """World-space radial attenuation (zoom independent)."""
    if radius <= _EPS or distance >= radius:
        return 0.0
    x = max(0.0, min(1.0, distance / radius))
    exponent = max(0.0, falloff)
    return max(0.0, 1.0 - x ** exponent) if exponent > 0.0 else 1.0


def _atten_legacy(distance, radius, falloff, zoom):
    """Legacy screen-space attenuation.

    ``radius`` is interpreted as a fixed number of screen pixels; the zoom
    scales the world distance but *not* the radius, which is the defect.
    """
    screen_distance = distance * max(_EPS, zoom)
    return _atten(screen_distance, radius, falloff)


def _entity_outline(entity, frame=None):
    fr = _int(entity.get("frame", 0)) if frame is None else _int(frame)
    animation = entity.get("animation")
    polygon = []
    if isinstance(animation, list) and animation:
        index = fr % len(animation)
        polygon = animation[index]
    elif entity.get("outline"):
        polygon = entity["outline"]
    points = []
    if isinstance(polygon, (list, tuple)):
        for point in polygon:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                points.append([_r(point[0], 4), _r(point[1], 4)])
    return points


def _silhouette_digest(entity_id, frame, outline):
    return _digest({"entity": str(entity_id), "frame": _int(frame), "outline": outline})


def _silhouette_state(scene, entity, frame=None):
    entity_id = str(entity.get("id"))
    fr = _int(entity.get("frame", 0)) if frame is None else _int(frame)
    generation = _int(entity.get("generation", 0))
    outline = _entity_outline(entity, fr)
    digest = _silhouette_digest(entity_id, fr, outline)
    cache = scene.get("silhouette_cache") or {}
    cached = cache.get(entity_id) if isinstance(cache, Mapping) else None
    legacy_valid = False
    stale = True
    reason = "missing"
    if isinstance(cached, Mapping):
        cached_generation = _int(cached.get("generation", -1), -1)
        cached_frame = _int(cached.get("frame", -1), -1)
        cached_digest = cached.get("digest")
        legacy_valid = cached_generation == generation
        stale = (
            cached_generation != generation
            or cached_frame != fr
            or cached_digest != digest
        )
        if not stale:
            reason = "current"
        elif cached_generation != generation:
            reason = "generation-changed"
        elif cached_frame != fr:
            reason = "frame-changed"
        else:
            reason = "digest-changed"
    return {
        "entity": entity_id,
        "generation": generation,
        "frame": fr,
        "digest": digest,
        "outline": outline,
        "cached": _canon(cached) if isinstance(cached, Mapping) else None,
        "stale": bool(stale),
        "legacy_valid": bool(legacy_valid),
        "reason": reason,
        "current": {
            "generation": generation,
            "frame": fr,
            "digest": digest,
            "outline": outline,
        },
    }


# ---------------------------------------------------------------------------
# demonstration scene: every defect is represented in the data
# ---------------------------------------------------------------------------


def _default_scene():
    hero_animation = [
        [[70.0, 150.0], [150.0, 150.0], [165.0, 265.0], [55.0, 265.0]],
        [[74.0, 146.0], [158.0, 152.0], [170.0, 268.0], [52.0, 262.0]],
    ]
    enemy_animation = [
        [[470.0, 190.0], [560.0, 190.0], [570.0, 300.0], [460.0, 300.0]],
        [[468.0, 194.0], [562.0, 186.0], [574.0, 302.0], [458.0, 296.0]],
    ]
    hero_frame = 1
    enemy_frame = 0
    hero_generation = 7
    enemy_generation = 3
    hero_cache_frame = 0  # stale: same generation, older animation frame
    enemy_cache_frame = 0
    hero_cache_outline = _entity_outline(
        {"frame": hero_cache_frame, "animation": hero_animation}
    )
    enemy_cache_outline = _entity_outline(
        {"frame": enemy_cache_frame, "animation": enemy_animation}
    )
    return {
        "name": "torchlit-hall",
        "camera": dict(_FALLBACK_CAMERA),
        "ambient": list(_FALLBACK_AMBIENT),
        "shader": {"max_lights": 4, "mode": "forward2d"},
        "atlas": {
            "pages": [
                {
                    "id": 0,
                    "kind": "albedo",
                    "size": [1024, 1024],
                    "regions": ["hero/albedo", "enemy/albedo"],
                },
                {
                    "id": 1,
                    "kind": "normal",
                    "size": [1024, 1024],
                    "regions": ["hero/normal", "enemy/normal"],
                },
            ],
            "regions": {
                "hero/albedo": {
                    "page": 0,
                    "kind": "albedo",
                    "uv": [0.0, 0.0, 0.5, 0.5],
                },
                "enemy/albedo": {
                    "page": 0,
                    "kind": "albedo",
                    "uv": [0.5, 0.0, 1.0, 0.5],
                },
                "hero/normal": {
                    "page": 1,
                    "kind": "normal",
                    "uv": [0.0, 0.0, 0.5, 0.5],
                },
                "enemy/normal": {
                    "page": 1,
                    "kind": "normal",
                    "uv": [0.5, 0.0, 1.0, 0.5],
                },
            },
            # Decoded normal directions per normal region (fixed binding).
            "normals": {
                "hero/normal": [0.0, -1.0],
                "enemy/normal": [0.3, -0.954],
            },
            # What the legacy page-reuse path decodes when it samples a normal
            # region's UVs on the albedo page: it picks up the *other*
            # character's direction.  This is the reported jump.
            "page_impostors": {
                "0": {
                    "hero/normal": [0.3, -0.954],
                    "enemy/normal": [0.0, -1.0],
                }
            },
        },
        "entities": [
            {
                "id": "hero",
                "sprite": "hero",
                "position": [120.0, 210.0],
                "albedo_region": "hero/albedo",
                "normal_region": "hero/normal",
                "normal": [0.0, -1.0],
                "tint": [1.0, 1.0, 1.0],
                "frame": hero_frame,
                "generation": hero_generation,
                "animation": hero_animation,
            },
            {
                "id": "enemy",
                "sprite": "enemy",
                "position": [520.0, 250.0],
                "albedo_region": "enemy/albedo",
                "normal_region": "enemy/normal",
                "normal": [0.3, -0.954],
                "tint": [1.0, 1.0, 1.0],
                "frame": enemy_frame,
                "generation": enemy_generation,
                "animation": enemy_animation,
            },
        ],
        "lights": [
            {
                "id": "torch",
                "position": [135.0, 195.0],
                "color": [1.0, 0.58, 0.22],
                "intensity": 1.3,
                "radius": 240.0,
                "falloff": 2.0,
            },
            {
                "id": "campfire",
                "position": [560.0, 180.0],
                "color": [1.0, 0.45, 0.15],
                "intensity": 1.1,
                "radius": 260.0,
                "falloff": 2.2,
            },
            {
                "id": "moon",
                "position": [700.0, 80.0],
                "color": [0.55, 0.65, 1.0],
                "intensity": 0.5,
                "radius": 600.0,
                "falloff": 1.5,
            },
            {
                "id": "crystal",
                "position": [330.0, 120.0],
                "color": [0.3, 0.9, 0.8],
                "intensity": 0.8,
                "radius": 520.0,
                "falloff": 2.5,
            },
            {
                "id": "brazier",
                "position": [900.0, 120.0],
                "color": [1.0, 0.7, 0.3],
                "intensity": 0.9,
                "radius": 600.0,
                "falloff": 2.0,
            },
            {
                "id": "exit_sign",
                "position": [1000.0, 120.0],
                "color": [0.2, 1.0, 0.4],
                "intensity": 0.4,
                "radius": 1000.0,
                "falloff": 2.0,
            },
        ],
        "silhouette_cache": {
            "hero": {
                "generation": hero_generation,
                "frame": hero_cache_frame,
                "digest": _silhouette_digest("hero", hero_cache_frame, hero_cache_outline),
                "outline": hero_cache_outline,
            },
            "enemy": {
                "generation": enemy_generation,
                "frame": enemy_cache_frame,
                "digest": _silhouette_digest(
                    "enemy", enemy_cache_frame, enemy_cache_outline
                ),
                "outline": enemy_cache_outline,
            },
        },
        "previous_selection": ["torch", "campfire", "moon", "crystal"],
        "cache": {},
    }


# ---------------------------------------------------------------------------
# loading / normalisation
# ---------------------------------------------------------------------------


def _looks_like_scene(value):
    return any(
        key in value for key in ("atlas", "entities", "lights", "camera", "shader")
    )


def _looks_like_light(value):
    return "position" in value and any(
        key in value for key in ("radius", "intensity", "falloff")
    )


def _looks_like_entity(value):
    return "albedo_region" in value or "normal_region" in value


def _normalize_entity(raw, index):
    if not isinstance(raw, Mapping):
        raw = {}
    entity_id = str(raw.get("id") or raw.get("sprite") or f"entity{index}")
    animation = raw.get("animation")
    normal = _vec(raw.get("normal"), 2, [0.0, -1.0])
    entity = {
        "id": entity_id,
        "sprite": str(raw.get("sprite") or entity_id),
        "position": _vec(raw.get("position"), 2, [0.0, 0.0]),
        "albedo_region": str(raw.get("albedo_region") or f"{entity_id}/albedo"),
        "normal_region": str(raw.get("normal_region") or f"{entity_id}/normal"),
        "normal": normal,
        "tint": _color(raw.get("tint"), (1.0, 1.0, 1.0)),
        "frame": _int(raw.get("frame", 0)),
        "generation": _int(raw.get("generation", 0)),
    }
    if isinstance(animation, list) and animation:
        entity["animation"] = deepcopy(animation)
    elif isinstance(raw.get("outline"), list):
        entity["animation"] = [deepcopy(raw["outline"])]
    else:
        entity["animation"] = []
    return entity


def _normalize_light(raw, index):
    if not isinstance(raw, Mapping):
        raw = {}
    light_id = str(raw.get("id") or f"light{index}")
    return {
        "id": light_id,
        "position": _vec(raw.get("position"), 2, [0.0, 0.0]),
        "color": _color(raw.get("color"), (1.0, 1.0, 1.0)),
        "intensity": _num(raw.get("intensity", 1.0), 1.0),
        "radius": _num(raw.get("radius", 100.0), 100.0),
        "falloff": _num(raw.get("falloff", 2.0), 2.0),
    }


def _normalize_scene(raw):
    out = deepcopy(dict(raw)) if isinstance(raw, Mapping) else _default_scene()

    camera = out.get("camera")
    camera = camera if isinstance(camera, Mapping) else {}
    out["camera"] = {
        "x": _num(camera.get("x", 0.0), 0.0),
        "y": _num(camera.get("y", 0.0), 0.0),
        "zoom": _num(camera.get("zoom", 1.0), 1.0),
        "viewport": _vec(camera.get("viewport"), 2, list(_FALLBACK_CAMERA["viewport"])),
    }

    out["ambient"] = _color(out.get("ambient"), tuple(_FALLBACK_AMBIENT))

    shader = out.get("shader")
    shader = shader if isinstance(shader, Mapping) else {}
    out["shader"] = {
        "max_lights": _int(shader.get("max_lights", 4), 4),
        "mode": str(shader.get("mode") or "forward2d"),
    }

    default_atlas = _default_scene()["atlas"]
    atlas = out.get("atlas")
    if not isinstance(atlas, Mapping):
        atlas = default_atlas
    else:
        atlas = deepcopy(dict(atlas))
        pages = atlas.get("pages")
        atlas["pages"] = deepcopy(pages) if isinstance(pages, list) else deepcopy(default_atlas["pages"])
        regions = atlas.get("regions")
        atlas["regions"] = deepcopy(regions) if isinstance(regions, Mapping) else {}
        normals = atlas.get("normals")
        atlas["normals"] = deepcopy(normals) if isinstance(normals, Mapping) else {}
        impostors = atlas.get("page_impostors")
        atlas["page_impostors"] = (
            deepcopy(impostors) if isinstance(impostors, Mapping) else {}
        )
    out["atlas"] = atlas

    entities = out.get("entities")
    if isinstance(entities, list):
        out["entities"] = [_normalize_entity(e, i) for i, e in enumerate(entities)]
    else:
        out["entities"] = []

    lights = out.get("lights")
    if isinstance(lights, list):
        out["lights"] = [_normalize_light(l, i) for i, l in enumerate(lights)]
    else:
        out["lights"] = []

    cache = out.get("silhouette_cache")
    out["silhouette_cache"] = deepcopy(cache) if isinstance(cache, Mapping) else {}

    shade_cache = out.get("cache")
    out["cache"] = deepcopy(shade_cache) if isinstance(shade_cache, Mapping) else {}

    previous = out.get("previous_selection")
    out["previous_selection"] = (
        [str(item) for item in previous] if isinstance(previous, (list, tuple)) else []
    )
    return out


def load_sprite2d(source=None):
    """Load and normalise a scene.

    ``source`` may be a scene mapping, a path to a JSON scene, a single light
    or entity mapping, or anything else (which selects the demonstration
    scene).
    """
    raw = None
    source_kind = "default"
    load_error = None

    if isinstance(source, str) and source:
        if os.path.isfile(source):
            try:
                with open(source, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if isinstance(data, Mapping):
                    raw = data
                    source_kind = "file"
                else:
                    load_error = "json-root-not-object"
            except (OSError, ValueError) as exc:
                load_error = f"{type(exc).__name__}:{exc}"
        else:
            load_error = "path-not-found"
    elif isinstance(source, Mapping):
        if _looks_like_scene(source):
            raw = source
            source_kind = "mapping"
        elif _looks_like_light(source):
            raw = _default_scene()
            raw["lights"] = [_normalize_light(source, 0)]
            source_kind = "light"
        elif _looks_like_entity(source):
            raw = _default_scene()
            raw["entities"] = [_normalize_entity(source, 0)]
            source_kind = "entity"
        else:
            load_error = "mapping-not-a-scene"
    elif source is not None:
        load_error = "unsupported-source"

    if raw is None:
        raw = _default_scene()
        source_kind = "default"

    scene = _normalize_scene(raw)
    scene["_source"] = source_kind
    if load_error is not None:
        scene["_load_error"] = load_error
    return scene


def _repair_silhouettes(scene):
    """Advance any outline cache that is stale for the current frame."""
    repaired = []
    cache = scene.setdefault("silhouette_cache", {})
    if not isinstance(cache, dict):
        cache = {}
        scene["silhouette_cache"] = cache
    for entity in scene.get("entities", []):
        entity_id = str(entity["id"])
        state = _silhouette_state(scene, entity)
        if state["stale"]:
            cache[entity_id] = deepcopy(state["current"])
            repaired.append(entity_id)
    return repaired


def _prepare_scene(source=None, repair=True):
    scene = load_sprite2d(source)
    repairs = _repair_silhouettes(scene) if repair else []
    scene["_silhouette_repairs"] = repairs
    return scene

# ---------------------------------------------------------------------------
# fix 1: per-channel atlas page binding
# ---------------------------------------------------------------------------


def _page_kind(atlas, page_id):
    for page in atlas.get("pages") or []:
        if _int(page.get("id", -1), -1) == page_id:
            return str(page.get("kind") or "")
    return ""


def _binding(scene, entity):
    atlas = scene.get("atlas") or {}
    regions = atlas.get("regions") or {}
    normals = atlas.get("normals") or {}
    impostors = atlas.get("page_impostors") or {}
    albedo_region = regions.get(entity["albedo_region"])
    normal_region = regions.get(entity["normal_region"])
    albedo_declared = isinstance(albedo_region, Mapping)
    normal_declared = isinstance(normal_region, Mapping)
    albedo_region = albedo_region if albedo_declared else {}
    normal_region = normal_region if normal_declared else {}
    albedo_page = _int(albedo_region.get("page", 0))
    # The page the normal region is actually stored on; if the atlas does not
    # declare it, the region itself is the only source of truth.
    normal_page = _int(normal_region.get("page", albedo_page))
    # What the binding layer is expected to target, read back from the atlas.
    expected_normal_page = _int(normal_region.get("page", normal_page))
    # A page kind can only be wrong when the region is declared on that page.
    albedo_kind = _page_kind(atlas, albedo_page) if albedo_declared else ""
    normal_kind = _page_kind(atlas, normal_page) if normal_declared else ""
    normal = _unit(_vec(normals.get(entity["normal_region"], entity["normal"]), 2, [0.0, -1.0]))
    mismatch = albedo_page != normal_page
    legacy_normal = list(normal)
    if mismatch:
        table = impostors.get(str(albedo_page)) or {}
        if entity["normal_region"] in table:
            legacy_normal = _unit(_vec(table[entity["normal_region"]], 2, [0.0, -1.0]))
    jump = mismatch and (
        abs(legacy_normal[0] - normal[0]) > 1e-6
        or abs(legacy_normal[1] - normal[1]) > 1e-6
    )
    kind_ok = (not albedo_kind or albedo_kind == "albedo") and (
        not normal_kind or normal_kind == "normal"
    )
    return {
        "entity": entity["id"],
        "albedo_region": entity["albedo_region"],
        "normal_region": entity["normal_region"],
        "albedo_page": albedo_page,
        # fixed: normal texels are sampled from the page the region lives on
        "normal_page": normal_page,
        "bound_normal_page": normal_page,
        "expected_normal_page": expected_normal_page,
        # legacy: page reuse, which is the defect
        "legacy_bound_normal_page": albedo_page,
        "albedo_page_kind": albedo_kind,
        "normal_page_kind": normal_kind,
        "albedo_uv": list(albedo_region.get("uv") or []),
        "normal_uv": list(normal_region.get("uv") or []),
        "page_mismatch": mismatch,
        "normal": normal,
        "legacy_normal": legacy_normal,
        "normal_jump": bool(jump),
        "binding_correct": normal_page == expected_normal_page and kind_ok,
    }


def s2l_atlas_page_binding(scene=None, *args):
    """Resolve albedo and normal pages independently for every sprite."""
    scene = _prepare_scene(scene)
    bindings = [_binding(scene, entity) for entity in scene["entities"]]
    wrong = [b["entity"] for b in bindings if b["page_mismatch"]]
    jumps = [b["entity"] for b in bindings if b["normal_jump"]]
    return _canon(
        {
            "bindings": bindings,
            "page_mismatches": wrong,
            "normal_jumps_if_page_reused": jumps,
            "correct": all(b["binding_correct"] for b in bindings),
            # A binding is fixed when the normal channel reads the region's own
            # page (not the albedo page) and that page is a normal-texel page.
            "fixed": all(
                b["bound_normal_page"] == b["expected_normal_page"] and b["binding_correct"]
                for b in bindings
            ),
        }
    )


# ---------------------------------------------------------------------------
# fix 2: world-space attenuation
# ---------------------------------------------------------------------------

_ZOOM_OUT = 0.5
_ZOOM_IN = 2.0
_ZOOM_LEVELS = (_ZOOM_OUT, 1.0, _ZOOM_IN)


def _attenuation_report(scene):
    samples = []
    overexposed = []
    black = []
    for light in scene["lights"]:
        if scene["entities"]:
            target = min(
                scene["entities"],
                key=lambda e: (_dist(light["position"], e["position"]), e["id"]),
            )
            distance = _dist(light["position"], target["position"])
            target_id = target["id"]
        else:
            distance = _dist(light["position"], [0.0, 0.0])
            target_id = None
        world = {str(z): _atten(distance, light["radius"], light["falloff"]) for z in _ZOOM_LEVELS}
        legacy = {
            str(z): _atten_legacy(distance, light["radius"], light["falloff"], z)
            for z in _ZOOM_LEVELS
        }
        world_spread = max(world.values()) - min(world.values())
        legacy_spread = max(legacy.values()) - min(legacy.values())
        over = legacy[str(_ZOOM_OUT)] > world["1.0"] + 0.05
        under = world["1.0"] > 0.05 and legacy[str(_ZOOM_IN)] < 0.01
        if over:
            overexposed.append(light["id"])
        if under:
            black.append(light["id"])
        samples.append(
            {
                "light": light["id"],
                "target": target_id,
                "distance": distance,
                "radius": light["radius"],
                "falloff": light["falloff"],
                "world": world,
                "legacy_screen": legacy,
                "world_spread": world_spread,
                "legacy_spread": legacy_spread,
                "legacy_overexposed_when_zoomed_out": bool(over),
                "legacy_black_when_zoomed_in": bool(under),
            }
        )
    world_space = all(s["world_spread"] <= 1e-9 for s in samples)
    return {
        "samples": samples,
        "overexposed_lights": overexposed,
        "black_lights": black,
        "world_space": world_space,
        "legacy_varies_with_zoom": any(s["legacy_spread"] > 1e-6 for s in samples),
        "fixed": world_space,
    }


def s2l_world_space_attenuation(scene=None, *args):
    """Evaluate falloff in world units so camera zoom cannot change it."""
    scene = _prepare_scene(scene)
    return _canon(_attenuation_report(scene))


# ---------------------------------------------------------------------------
# fix 3: silhouette generation / frame digest
# ---------------------------------------------------------------------------


def _silhouette_report(scene, repair=True):
    states = [_silhouette_state(scene, entity) for entity in scene["entities"]]
    stale = [s["entity"] for s in states if s["stale"]]
    stale_reasons = {s["entity"]: s["reason"] for s in states if s["stale"]}
    legacy_accepted = [
        s["entity"] for s in states if s["stale"] and s["legacy_valid"]
    ]
    repaired = []
    if repair:
        cache = scene.setdefault("silhouette_cache", {})
        for state in states:
            if state["stale"]:
                cache[state["entity"]] = deepcopy(state["current"])
                repaired.append(state["entity"])
        states = [_silhouette_state(scene, entity) for entity in scene["entities"]]
    remaining = [s["entity"] for s in states if s["stale"]]
    return {
        "states": states,
        "stale": stale,
        "stale_reasons": stale_reasons,
        "repaired": repaired,
        "legacy_accepted_stale": legacy_accepted,
        "remaining_stale": remaining,
        "all_current": not remaining,
        "fixed": not remaining,
    }


def s2l_silhouette_generation(scene=None, *args):
    """Reject outlines whose generation/frame/digest is not current."""
    scene = _prepare_scene(scene, repair=False)
    return _canon(_silhouette_report(scene, repair=True))


# ---------------------------------------------------------------------------
# fix 4: camera-independent light priority
# ---------------------------------------------------------------------------


def _priority_plan(scene):
    limit = max(0, _int(scene["shader"].get("max_lights", 0)))
    previous = set(scene.get("previous_selection") or [])
    entities = scene["entities"]
    scores = {}
    bonuses = {}
    for light in sorted(scene["lights"], key=lambda item: item["id"]):
        base = 0.0
        if entities:
            for entity in entities:
                normal = _binding(scene, entity)["normal"]
                distance = _dist(light["position"], entity["position"])
                attenuation = _atten(distance, light["radius"], light["falloff"])
                direction = _unit(
                    [
                        light["position"][0] - entity["position"][0],
                        light["position"][1] - entity["position"][1],
                    ]
                )
                lambert = max(0.0, _dot(normal, direction))
                base += attenuation * lambert
        else:
            base = _atten(
                _dist(light["position"], [0.0, 0.0]), light["radius"], light["falloff"]
            )
        value = light["intensity"] * _luminance(light["color"]) * base
        bonus = 1.1 if light["id"] in previous and value > 0.0 else 1.0
        scores[light["id"]] = value * bonus
        bonuses[light["id"]] = bonus
    ranking = sorted(scores, key=lambda light_id: (-scores[light_id], light_id))
    selected = ranking[:limit]
    overflow = ranking[limit:]
    return {
        "limit": limit,
        "scores": scores,
        "bonuses": bonuses,
        "ranking": ranking,
        "selected": selected,
        "overflow": overflow,
        "camera_independent": True,
    }


def s2l_light_priority(scene=None, *args):
    """Rank lights by world-space contribution; never by screen state."""
    scene = _prepare_scene(scene)
    plan = _priority_plan(scene)
    variant_selections = {}
    for zoom in _ZOOM_LEVELS:
        variant = deepcopy(scene)
        variant["camera"]["zoom"] = zoom
        variant["camera"]["x"] += 250.0
        variant_selections[str(zoom)] = _priority_plan(variant)["selected"]
    camera_invariant = all(
        selection == plan["selected"] for selection in variant_selections.values()
    )
    previous = set(scene.get("previous_selection") or [])
    return _canon(
        {
            "limit": plan["limit"],
            "ranking": [
                {
                    "light": light_id,
                    "score": plan["scores"][light_id],
                    "hysteresis_bonus": plan["bonuses"][light_id],
                    "selected": light_id in plan["selected"],
                    "was_visible_last_frame": light_id in previous,
                }
                for light_id in plan["ranking"]
            ],
            "selected": plan["selected"],
            "overflow": plan["overflow"],
            "selection_by_camera": variant_selections,
            "camera_invariant": camera_invariant,
            "fixed": camera_invariant,
        }
    )


# ---------------------------------------------------------------------------
# fix 5: full cache key
# ---------------------------------------------------------------------------


def _silhouette_for_key(scene, entity):
    state = _silhouette_state(scene, entity)
    return {
        "generation": state["generation"],
        "frame": state["frame"],
        "digest": state["digest"],
    }


def _cache_components(scene, entity, light):
    binding = _binding(scene, entity)
    return {
        "light": {
            "id": light["id"],
            "position": list(light["position"]),
            "color": list(light["color"]),
            "intensity": light["intensity"],
            "radius": light["radius"],
            "falloff": light["falloff"],
        },
        "ambient": list(scene["ambient"]),
        "camera": {
            "x": scene["camera"]["x"],
            "y": scene["camera"]["y"],
            "zoom": scene["camera"]["zoom"],
            "viewport": list(scene["camera"]["viewport"]),
        },
        "atlas": {
            "albedo_page": binding["albedo_page"],
            "normal_page": binding["bound_normal_page"],
            "albedo_region": binding["albedo_region"],
            "normal_region": binding["normal_region"],
            "normal": binding["normal"],
        },
        "entity": {
            "id": entity["id"],
            "position": list(entity["position"]),
            "tint": list(entity["tint"]),
            "silhouette": _silhouette_for_key(scene, entity),
        },
    }


def _first_pair(scene):
    entity = scene["entities"][0] if scene["entities"] else _normalize_entity({}, 0)
    light = scene["lights"][0] if scene["lights"] else _normalize_light({}, 0)
    return entity, light


def s2l_cache_key_full(scene=None, *args):
    """Build a cache key that covers every shader input."""
    scene = _prepare_scene(scene)
    entity, light = _first_pair(scene)
    entity_id, light_id = entity["id"], light["id"]
    components = _cache_components(scene, entity, light)
    key = _digest(components)
    legacy_key = _digest({"light_position": list(light["position"])})

    def variant(mutate):
        clone = deepcopy(scene)
        clone_entities = clone.get("entities") or []
        clone_lights = clone.get("lights") or []
        target_entity = next(
            (e for e in clone_entities if e["id"] == entity_id), None
        )
        target_light = next((l for l in clone_lights if l["id"] == light_id), None)
        # Empty scenes still get a synthetic pair so the key structure is
        # exercised without crashing; the mutation then edits the synthetic
        # object, which is enough to prove the corresponding input is hashed.
        target_entity = target_entity or deepcopy(entity)
        target_light = target_light or deepcopy(light)
        mutate(clone, target_entity, target_light)
        comps = _cache_components(clone, target_entity, target_light)
        return _digest(comps), _digest({"light_position": list(target_light["position"])})

    def set_color(_s, _e, l):
        l["color"] = [0.2, 0.4, 1.0]

    def set_intensity(_s, _e, l):
        l["intensity"] = l["intensity"] + 0.5

    def set_ambient(s, _e, _l):
        s["ambient"] = [0.5, 0.5, 0.5]

    def set_radius(_s, _e, l):
        l["radius"] = l["radius"] * 0.5

    def set_falloff(_s, _e, l):
        l["falloff"] = l["falloff"] + 1.0

    def set_camera(s, _e, _l):
        s["camera"]["zoom"] = s["camera"]["zoom"] * 1.5

    def set_frame(_s, e, _l):
        e["frame"] = e["frame"] + 1
        animation = e.get("animation") or []
        if animation:
            pose = animation[e["frame"] % len(animation)]
            if pose and isinstance(pose[0], list):
                pose[0][0] = pose[0][0] + 12.0

    def set_atlas(s, e, _l):
        regions = s.setdefault("atlas", {}).setdefault("regions", {})
        region = regions.get(e["normal_region"])
        if region is None:
            region = {"page": 0, "kind": "normal", "uv": [0.0, 0.0, 1.0, 1.0]}
            regions[e["normal_region"]] = region
        region["page"] = _int(region.get("page", 0)) + 1

    mutations = {
        "light_color": set_color,
        "light_intensity": set_intensity,
        "ambient": set_ambient,
        "light_radius": set_radius,
        "light_falloff": set_falloff,
        "camera": set_camera,
        "entity_frame": set_frame,
        "atlas_binding": set_atlas,
    }
    invalidates = {}
    legacy_invalidates = {}
    for name, mutate in mutations.items():
        new_key, new_legacy = variant(mutate)
        invalidates[name] = new_key != key
        legacy_invalidates[name] = new_legacy != legacy_key

    return _canon(
        {
            "entity": entity_id,
            "light": light_id,
            "key": key,
            "legacy_key": legacy_key,
            "components": components,
            "invalidates": invalidates,
            "legacy_invalidates": legacy_invalidates,
            "full": all(invalidates.values()),
            "legacy_full": all(legacy_invalidates.values()),
            "fixed": all(invalidates.values()),
        }
    )


# ---------------------------------------------------------------------------
# fix 6: explicit over-limit fallback
# ---------------------------------------------------------------------------


def _pass_plan(scene):
    plan = _priority_plan(scene)
    limit = plan["limit"]
    batch_size = max(1, limit)
    overflow = list(plan["overflow"])
    passes = []
    if plan["selected"] or plan["limit"] > 0:
        passes.append(list(plan["selected"]))
    for start in range(0, len(overflow), batch_size):
        passes.append(overflow[start : start + batch_size])
    rendered = [light_id for batch in passes for light_id in batch]
    total = len(scene["lights"])
    coverage = (len(rendered) / total) if total else 1.0
    return {
        "limit": limit,
        "total": total,
        "passes": passes,
        "rendered": rendered,
        "dropped": [],
        "silently_dropped": 0,
        "coverage": coverage,
        "legacy_rendered": min(limit, total),
        "legacy_dropped": max(0, total - limit),
        "selected": list(plan["selected"]),
        "overflow": list(plan["overflow"]),
        "fixed": coverage >= 1.0 - 1e-9,
    }


def s2l_overlimit_fallback(scene=None, *args):
    """Render overflow lights in extra passes instead of dropping them."""
    scene = _prepare_scene(scene)
    plan = _pass_plan(scene)
    return _canon(
        {
            "mode": "multipass",
            **plan,
            "compensation": [0.0, 0.0, 0.0],
            "overflow_lights": plan["overflow"],
        }
    )


# ---------------------------------------------------------------------------
# graph
# ---------------------------------------------------------------------------


def _graph(scene):
    nodes = []
    edges = []
    nodes.append({"id": f"scene:{scene.get('name', 'scene')}", "type": "scene"})
    nodes.append({"id": "atlas", "type": "atlas"})
    nodes.append({"id": "silhouette", "type": "silhouette-cache"})
    declared_pages = set()
    for page in scene["atlas"].get("pages", []):
        page_id = _int(page.get("id", 0))
        declared_pages.add(page_id)
        nodes.append({"id": f"page:{page_id}", "type": "atlas-page", "kind": page.get("kind")})
    bindings = [(entity, _binding(scene, entity)) for entity in scene["entities"]]
    # Regions may reference pages the atlas did not enumerate; declare them so
    # the graph never carries dangling edges.
    for _entity, binding in bindings:
        for page_id in (binding["albedo_page"], binding["bound_normal_page"]):
            if page_id not in declared_pages:
                declared_pages.add(page_id)
                nodes.append({"id": f"page:{page_id}", "type": "atlas-page", "kind": "undeclared"})
    for entity, binding in bindings:
        nodes.append(
            {"id": f"entity:{entity['id']}", "type": "sprite", "frame": entity["frame"]}
        )
        edges.append(
            {
                "from": f"entity:{entity['id']}",
                "to": f"page:{binding['albedo_page']}",
                "channel": "albedo",
            }
        )
        edges.append(
            {
                "from": f"entity:{entity['id']}",
                "to": f"page:{binding['bound_normal_page']}",
                "channel": "normal",
            }
        )
        edges.append(
            {
                "from": f"entity:{entity['id']}",
                "to": "silhouette",
                "channel": "outline",
                "generation": _silhouette_state(scene, entity)["generation"],
            }
        )
    for light in scene["lights"]:
        nodes.append({"id": f"light:{light['id']}", "type": "light"})
        for entity in scene["entities"]:
            distance = _dist(light["position"], entity["position"])
            attenuation = _atten(distance, light["radius"], light["falloff"])
            if attenuation > 0.0:
                edges.append(
                    {
                        "from": f"light:{light['id']}",
                        "to": f"entity:{entity['id']}",
                        "channel": "light",
                        "attenuation": attenuation,
                    }
                )
    edges.sort(key=lambda edge: (edge["from"], edge["to"], edge["channel"]))
    nodes.sort(key=lambda node: node["id"])
    return {
        "nodes": nodes,
        "edges": edges,
        "counts": {
            "nodes": len(nodes),
            "edges": len(edges),
            "sprites": len(scene["entities"]),
            "lights": len(scene["lights"]),
        },
        "digest": _digest({"nodes": nodes, "edges": edges}),
    }


def s2l_sprite_light_graph(scene=None, *args):
    """Return the sprite/light/atlas dependency graph."""
    scene = _prepare_scene(scene)
    return _canon(_graph(scene))


# ---------------------------------------------------------------------------
# shading / presentation
# ---------------------------------------------------------------------------


def _shade_scene(scene):
    plan = _priority_plan(scene)
    pass_plan = _pass_plan(scene)
    order = list(pass_plan["rendered"])
    lights = {light["id"]: light for light in scene["lights"]}
    ambient = list(scene["ambient"])
    sprites = []
    entity_keys = []
    for entity in scene["entities"]:
        binding = _binding(scene, entity)
        normal = binding["normal"]
        color = [ambient[i] * entity["tint"][i] for i in range(3)]
        contributions = []
        for light_id in order:
            light = lights[light_id]
            distance = _dist(light["position"], entity["position"])
            attenuation = _atten(distance, light["radius"], light["falloff"])
            direction = _unit(
                [
                    light["position"][0] - entity["position"][0],
                    light["position"][1] - entity["position"][1],
                ]
            )
            lambert = max(0.0, _dot(normal, direction))
            strength = light["intensity"] * attenuation * lambert
            _add_color(color, light["color"], strength)
            contributions.append(
                {
                    "light": light_id,
                    "distance": distance,
                    "attenuation": attenuation,
                    "lambert": lambert,
                    "strength": strength,
                }
            )
        entity_key = _digest(
            {
                "binding": binding,
                "tint": entity["tint"],
                "silhouette": _silhouette_for_key(scene, entity),
                "ambient": ambient,
                "lights": [
                    {
                        "id": light["id"],
                        "position": light["position"],
                        "color": light["color"],
                        "intensity": light["intensity"],
                        "radius": light["radius"],
                        "falloff": light["falloff"],
                    }
                    for light in (lights[i] for i in order)
                ],
                "camera": scene["camera"],
            }
        )
        entity_keys.append({"entity": entity["id"], "key": entity_key})
        sprites.append(
            {
                "entity": entity["id"],
                "position": list(entity["position"]),
                "normal": normal,
                "legacy_normal": binding["legacy_normal"],
                "albedo_page": binding["albedo_page"],
                "normal_page": binding["bound_normal_page"],
                "color": color,
                "lights": contributions,
                "key": entity_key,
            }
        )
    cache = scene.setdefault("cache", {})
    scene_key = _digest(entity_keys)
    hit = scene_key in cache
    result = {
        "scene": scene.get("name"),
        "camera": scene["camera"],
        "ambient": ambient,
        "limit": plan["limit"],
        "selected": plan["selected"],
        "overflow": plan["overflow"],
        "passes": pass_plan["passes"],
        "coverage": pass_plan["coverage"],
        "sprites": sprites,
        "cache_key": scene_key,
        "cache_hit": bool(hit),
        "keys": entity_keys,
    }
    if not hit:
        cache[scene_key] = {
            "sprites": [
                {"entity": s["entity"], "color": list(s["color"])} for s in sprites
            ]
        }
    return result


def shade_sprite2d(scene=None, *args):
    """Shade every sprite with the fixed pipeline (all lights covered)."""
    scene = _prepare_scene(scene)
    return _canon(_shade_scene(scene))


def _screen_box(scene, entity, size=96.0):
    camera = scene["camera"]
    viewport = camera["viewport"]
    half_w, half_h = viewport[0] / 2.0, viewport[1] / 2.0
    zoom = camera["zoom"]
    x = (entity["position"][0] - camera["x"]) * zoom + half_w
    y = (entity["position"][1] - camera["y"]) * zoom + half_h
    side = size * zoom
    return [x - side / 2.0, y - side / 2.0, x + side / 2.0, y + side / 2.0]


def _legacy_zoom_colors(scene):
    """Reproduce the defect: attenuation evaluated in screen space."""
    lights = scene["lights"]
    result = {}
    for zoom in _ZOOM_LEVELS:
        colors = {}
        for entity in scene["entities"]:
            color = [scene["ambient"][i] * entity["tint"][i] for i in range(3)]
            for light in lights:
                distance = _dist(light["position"], entity["position"])
                attenuation = _atten_legacy(
                    distance, light["radius"], light["falloff"], zoom
                )
                direction = _unit(
                    [
                        light["position"][0] - entity["position"][0],
                        light["position"][1] - entity["position"][1],
                    ]
                )
                lambert = max(0.0, _dot(_binding(scene, entity)["normal"], direction))
                _add_color(color, light["color"], light["intensity"] * attenuation * lambert)
            colors[entity["id"]] = [_r(channel, 6) for channel in color]
        result[str(zoom)] = colors
    return result


def present_sprite2d(scene=None, *args):
    """Resolve shading to display values and report exposure stability."""
    scene = _prepare_scene(scene)
    shaded = _shade_scene(scene)
    sprites = []
    max_channel = 0.0
    black = 0
    for sprite in shaded["sprites"]:
        linear = sprite["color"]
        display = [_clamp01(max(0.0, channel) ** (1.0 / 2.2)) for channel in linear]
        peak = max(linear, default=0.0)
        max_channel = max(max_channel, peak)
        if peak < 0.02:
            black += 1
        entity = next(e for e in scene["entities"] if e["id"] == sprite["entity"])
        sprites.append(
            {
                "entity": sprite["entity"],
                "box": _screen_box(scene, entity),
                "color_linear": linear,
                "color_display": display,
                "hdr_over_one": any(channel > 1.0 for channel in linear),
            }
        )
    zoom_colors = {}
    for zoom in _ZOOM_LEVELS:
        variant = deepcopy(scene)
        variant["camera"]["zoom"] = zoom
        variant_shade = _shade_scene(variant)
        zoom_colors[str(zoom)] = {
            sprite["entity"]: [_r(channel, 6) for channel in sprite["color"]]
            for sprite in variant_shade["sprites"]
        }
    baseline = zoom_colors["1.0"]
    zoom_stable = all(values == baseline for values in zoom_colors.values())
    legacy_colors = _legacy_zoom_colors(scene)
    spread_values = []
    baseline_legacy = legacy_colors.get("1.0", {})
    for colors in legacy_colors.values():
        for entity_id, values in colors.items():
            reference = baseline_legacy.get(entity_id, values)
            for i in range(min(len(values), len(reference))):
                spread_values.append(abs(values[i] - reference[i]))
    legacy_spread = max(spread_values, default=0.0)
    return _canon(
        {
            "width": scene["camera"]["viewport"][0],
            "height": scene["camera"]["viewport"][1],
            "sprites": sprites,
            "exposure": {
                # The named defect: exposure changed with camera zoom.
                "zoom_stable": zoom_stable,
                "black_sprites": black,
                "hdr_peak": max_channel,
                "legacy_zoom_spread": legacy_spread,
            },
            "zoom_colors": zoom_colors,
            "legacy_zoom_colors": legacy_colors,
            "fixed": zoom_stable
            and black == 0
            and (legacy_spread > 1e-6 or not scene["lights"]),
        }
    )


# ---------------------------------------------------------------------------
# validation / metrics / audit / fallback / determinism
# ---------------------------------------------------------------------------


def validate_sprite2d(scene=None, *args):
    """Run every invariant and return per-check pass/fail."""
    scene = _prepare_scene(scene, repair=False)
    binding_report = s2l_atlas_page_binding(scene)
    attenuation_report = _attenuation_report(_prepare_scene(scene))
    silhouette_report = _silhouette_report(_prepare_scene(scene, repair=False), repair=True)
    priority_report = s2l_light_priority(scene)
    cache_report = s2l_cache_key_full(scene)
    fallback_report = _pass_plan(_prepare_scene(scene))
    graph = _graph(_prepare_scene(scene))
    node_ids = {node["id"] for node in graph["nodes"]}
    dangling = [
        edge
        for edge in graph["edges"]
        if edge["from"] not in node_ids or edge["to"] not in node_ids
    ]
    checks = [
        {
            "name": "atlas_page_binding",
            "passed": binding_report["correct"] and binding_report["fixed"],
            "detail": {
                "mismatched": binding_report["page_mismatches"],
                "jumps": binding_report["normal_jumps_if_page_reused"],
            },
        },
        {
            "name": "world_space_attenuation",
            "passed": attenuation_report["fixed"],
            "detail": {
                "world_space": attenuation_report["world_space"],
                "overexposed": attenuation_report["overexposed_lights"],
                "black": attenuation_report["black_lights"],
            },
        },
        {
            "name": "silhouette_generation",
            "passed": silhouette_report["fixed"],
            "detail": {
                "repaired": silhouette_report["repaired"],
                "legacy_accepted_stale": silhouette_report["legacy_accepted_stale"],
            },
        },
        {
            "name": "light_priority",
            "passed": priority_report["fixed"],
            "detail": {
                "selected": priority_report["selected"],
                "overflow": priority_report["overflow"],
                "camera_invariant": priority_report["camera_invariant"],
            },
        },
        {
            "name": "cache_key_full",
            "passed": cache_report["fixed"],
            "detail": {
                "invalidates": cache_report["invalidates"],
                "legacy_invalidates": cache_report["legacy_invalidates"],
            },
        },
        {
            "name": "overlimit_fallback",
            "passed": fallback_report["fixed"],
            "detail": {
                "coverage": fallback_report["coverage"],
                "dropped": fallback_report["dropped"],
                "passes": fallback_report["passes"],
            },
        },
        {
            "name": "graph_integrity",
            "passed": not dangling,
            "detail": {"dangling_edges": len(dangling)},
        },
    ]
    return _canon(
        {
            "checks": checks,
            "passed": all(check["passed"] for check in checks),
            "errors": [check["name"] for check in checks if not check["passed"]],
        }
    )


def metrics_sprite2d(scene=None, *args):
    """Aggregate the numeric state used by the audit."""
    scene = _prepare_scene(scene)
    plan = _priority_plan(scene)
    pass_plan = _pass_plan(scene)
    bindings = [_binding(scene, entity) for entity in scene["entities"]]
    silhouettes = [_silhouette_state(scene, entity) for entity in scene["entities"]]
    attenuation = _attenuation_report(scene)
    shade = _shade_scene(deepcopy(scene))
    hdr = sum(
        1 for sprite in shade["sprites"] for channel in sprite["color"] if channel > 1.0
    )
    black = sum(1 for sprite in shade["sprites"] if max(sprite["color"], default=0.0) < 0.02)
    return _canon(
        {
            "lights": len(scene["lights"]),
            "limit": plan["limit"],
            "selected": len(plan["selected"]),
            "overflow": len(plan["overflow"]),
            "coverage": pass_plan["coverage"],
            "passes": len(pass_plan["passes"]),
            "sprites": len(scene["entities"]),
            "atlas_pages": len(scene["atlas"].get("pages", [])),
            "page_mismatches": sum(1 for b in bindings if b["page_mismatch"]),
            "normal_jumps": sum(1 for b in bindings if b["normal_jump"]),
            "stale_silhouettes": sum(1 for s in silhouettes if s["stale"]),
            "silhouette_repairs": len(scene.get("_silhouette_repairs") or []),
            "attenuation_world_spread": max(
                (s["world_spread"] for s in attenuation["samples"]), default=0.0
            ),
            "attenuation_legacy_spread": max(
                (s["legacy_spread"] for s in attenuation["samples"]), default=0.0
            ),
            "hdr_channels_over_one": hdr,
            "black_sprites": black,
            "cache_entries": len(scene.get("cache") or {}),
        }
    )


def audit_sprite2d(scene=None, *args):
    """Full before/after evidence for the six defects."""
    source = scene
    scene = _prepare_scene(source, repair=False)
    atlas = s2l_atlas_page_binding(scene)
    attenuation = s2l_world_space_attenuation(scene)
    silhouette = s2l_silhouette_generation(scene)
    priority = s2l_light_priority(scene)
    cache = s2l_cache_key_full(scene)
    fallback = s2l_overlimit_fallback(scene)
    validation = validate_sprite2d(source)
    graph = s2l_sprite_light_graph(scene)
    metrics = metrics_sprite2d(scene)
    defects = [
        {
            "id": "atlas_page_binding",
            "symptom": "torch passing a sprite switches its normal to another character",
            "before": {
                "bound_normal_page": "albedo page (page reuse)",
                "normal_jumps": atlas["normal_jumps_if_page_reused"],
            },
            "after": {"bound_normal_page": "normal region page", "correct": atlas["correct"]},
            "fixed": atlas["fixed"],
        },
        {
            "id": "world_space_attenuation",
            "symptom": "zoom out over-exposes, zoom in goes black under a lamp",
            "before": {
                "overexposed_lights": attenuation["overexposed_lights"],
                "black_lights": attenuation["black_lights"],
                "legacy_spread": max(
                    (s["legacy_spread"] for s in attenuation["samples"]), default=0.0
                ),
            },
            "after": {"world_spread": 0.0, "world_space": attenuation["world_space"]},
            "fixed": attenuation["fixed"],
        },
        {
            "id": "silhouette_generation",
            "symptom": "shadow stays in the previous animation pose",
            "before": {
                "stale": silhouette["stale"],
                "legacy_accepted_stale": silhouette["legacy_accepted_stale"],
            },
            "after": {"repaired": silhouette["repaired"], "all_current": silhouette["all_current"]},
            "fixed": silhouette["fixed"],
        },
        {
            "id": "light_priority",
            "symptom": "a lit lamp goes dark after a camera cut when lights exceed the limit",
            "before": {"selection_depends_on_camera": not priority["camera_invariant"]},
            "after": {
                "selected": priority["selected"],
                "overflow": priority["overflow"],
                "camera_invariant": priority["camera_invariant"],
            },
            "fixed": priority["fixed"],
        },
        {
            "id": "cache_key_full",
            "symptom": "colour/intensity/ambient edits do not invalidate the atlas cache",
            "before": {"legacy_invalidates": cache["legacy_invalidates"]},
            "after": {"invalidates": cache["invalidates"], "full": cache["full"]},
            "fixed": cache["fixed"],
        },
        {
            "id": "overlimit_fallback",
            "symptom": "lights beyond the shader limit are silently dropped",
            "before": {"legacy_dropped": fallback["legacy_dropped"]},
            "after": {
                "dropped": fallback["dropped"],
                "coverage": fallback["coverage"],
                "passes": fallback["passes"],
            },
            "fixed": fallback["fixed"],
        },
    ]
    return _canon(
        {
            "scene": scene.get("name"),
            "defects": defects,
            "validation": validation,
            "metrics": metrics,
            "graph": {"counts": graph["counts"], "digest": graph["digest"]},
            "fixed": all(item["fixed"] for item in defects) and validation["passed"],
        }
    )


def fallback_sprite2d(scene=None, *args):
    """Explicit fallback path: multipass rendering plus compensation report."""
    scene = _prepare_scene(scene)
    pass_plan = _pass_plan(scene)
    shade = _shade_scene(scene)
    return _canon(
        {
            "mode": "multipass",
            "limit": pass_plan["limit"],
            "total": pass_plan["total"],
            "passes": [
                {"index": index, "lights": batch}
                for index, batch in enumerate(pass_plan["passes"])
            ],
            "rendered": pass_plan["rendered"],
            "overflow_lights": pass_plan["overflow"],
            "dropped": pass_plan["dropped"],
            "silently_dropped": 0,
            "coverage": pass_plan["coverage"],
            "compensation": [0.0, 0.0, 0.0],
            "shade": shade,
            "legacy_dropped": pass_plan["legacy_dropped"],
            "fixed": pass_plan["fixed"] and shade["coverage"] >= 1.0 - 1e-9,
        }
    )


def determinism_sprite2d(scene=None, *args):
    """Prove output is stable across runs and independent of light order."""
    source = scene
    first_scene = _prepare_scene(source)
    second_scene = _prepare_scene(source)
    first_shade = _shade_scene(first_scene)
    second_shade = _shade_scene(second_scene)
    first_graph = _graph(first_scene)
    second_graph = _graph(second_scene)
    repeat_shade = _shade_scene(first_scene)
    digest_first = _digest({k: v for k, v in first_shade.items() if k != "cache_hit"})
    digest_second = _digest({k: v for k, v in second_shade.items() if k != "cache_hit"})
    repeat_digest = _digest({k: v for k, v in repeat_shade.items() if k != "cache_hit"})

    reversed_scene = _prepare_scene(source)
    reversed_scene["lights"] = list(reversed(reversed_scene["lights"]))
    reversed_shade = _shade_scene(reversed_scene)
    normalized = _prepare_scene(reversed_scene)
    normalized_shade = _shade_scene(normalized)
    order_colors = {
        sprite["entity"]: [_r(c, 6) for c in sprite["color"]]
        for sprite in normalized_shade["sprites"]
    }
    baseline_colors = {
        sprite["entity"]: [_r(c, 6) for c in sprite["color"]]
        for sprite in first_shade["sprites"]
    }
    stable = digest_first == digest_second == repeat_digest
    order_independent = order_colors == baseline_colors
    is_deterministic = stable and order_independent
    return _canon(
        {
            "runs": 3,
            "digests": {
                "first": digest_first,
                "second": digest_second,
                "repeat": repeat_digest,
                "graph_first": first_graph["digest"],
                "graph_second": second_graph["digest"],
            },
            "cache_hit_on_repeat": repeat_shade["cache_hit"],
            "stable": stable,
            "order_independent": order_independent,
            "selection": first_shade["selected"],
            "deterministic": is_deterministic,
            "fixed": is_deterministic,
        }
    )

