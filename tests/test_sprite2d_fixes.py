"""Behavioural tests for the six defects named by the task.

``test_sprite2d.py`` only checks the contract (every entry point returns
something).  These tests pin the actual fixes.
"""

import copy

import pytest

import graphics.sprite2d as mod


@pytest.fixture()
def scene():
    return mod.load_sprite2d()


def test_atlas_pages_bind_per_channel(scene):
    report = mod.s2l_atlas_page_binding(scene)
    assert report["correct"]
    assert report["page_mismatches"], "fixture must exercise split pages"
    for binding in report["bindings"]:
        assert binding["albedo_page"] != binding["normal_page"]
        assert binding["bound_normal_page"] == binding["normal_page"]
        assert binding["normal_page"] != binding["legacy_bound_normal_page"]
        # Fixed binding keeps this sprite's own normals; page reuse jumps.
        assert binding["normal_jump"]
        assert binding["normal"] != binding["legacy_normal"]


def test_atlas_binding_detects_a_bad_page(scene):
    broken = copy.deepcopy(scene)
    # Point the healthy normal region at the albedo page: the checker must
    # notice, proving ``correct`` is a real assertion.
    broken["atlas"]["regions"]["hero/normal"]["page"] = 0
    report = mod.s2l_atlas_page_binding(broken)
    assert not report["correct"]
    hero = next(b for b in report["bindings"] if b["entity"] == "hero")
    assert hero["normal_page_kind"] == "albedo"


def test_attenuation_is_world_space_across_zoom(scene):
    report = mod.s2l_world_space_attenuation(scene)
    assert report["world_space"]
    assert report["overexposed_lights"], "legacy path should over-expose zoomed out"
    assert report["black_lights"], "legacy path should go black zoomed in"
    for sample in report["samples"]:
        levels = list(sample["world"].values())
        assert max(levels) - min(levels) < 1e-12
        assert sample["legacy_spread"] > 0.0


def test_silhouette_generation_rejects_same_generation_old_frame(scene):
    report = mod.s2l_silhouette_generation(copy.deepcopy(scene))
    assert report["stale"], "fixture must contain a stale outline"
    # The legacy generation-only check would have accepted the stale outline.
    assert report["legacy_accepted_stale"]
    for entity_id in report["repaired"]:
        assert report["stale_reasons"][entity_id] == "frame-changed"
    assert report["all_current"]


def test_light_priority_is_camera_independent(scene):
    report = mod.s2l_light_priority(scene)
    assert report["camera_invariant"]
    assert len(report["selected"]) == report["limit"]
    assert report["overflow"]
    for selection in report["selection_by_camera"].values():
        assert selection == report["selected"]
    assert set(report["selected"]).isdisjoint(report["overflow"])
    # Hysteresis keeps a previously visible light inside a single-frame flip.
    previous = set(scene["previous_selection"])
    assert previous.issubset(set(report["selected"]))


def test_cache_key_covers_every_shader_input(scene):
    report = mod.s2l_cache_key_full(scene)
    assert report["full"]
    assert all(report["invalidates"].values())
    # The legacy position-only key missed colour, intensity and ambient.
    for field in ("light_color", "light_intensity", "ambient"):
        assert not report["legacy_invalidates"][field]


def test_overlimit_lights_are_not_dropped(scene):
    report = mod.s2l_overlimit_fallback(scene)
    assert report["fixed"]
    assert report["total"] > report["limit"]
    assert report["legacy_dropped"] == report["total"] - report["limit"]
    assert report["dropped"] == []
    assert report["coverage"] == 1.0
    assert len(report["passes"]) >= 2
    rendered = {light for batch in report["passes"] for light in batch}
    assert rendered == {light["id"] for light in scene["lights"]}


def test_validation_reports_all_checks(scene):
    report = mod.validate_sprite2d(scene)
    assert report["passed"], report["errors"]
    names = {check["name"] for check in report["checks"]}
    assert {
        "atlas_page_binding",
        "world_space_attenuation",
        "silhouette_generation",
        "light_priority",
        "cache_key_full",
        "overlimit_fallback",
        "graph_integrity",
    } <= names


def test_graph_edges_use_bound_pages(scene):
    graph = mod.s2l_sprite_light_graph(scene)
    normal_edges = [edge for edge in graph["edges"] if edge["channel"] == "normal"]
    assert normal_edges
    assert all(edge["to"] == "page:1" for edge in normal_edges)


def test_present_is_zoom_stable_but_legacy_is_not(scene):
    report = mod.present_sprite2d(scene)
    assert report["fixed"]
    assert report["exposure"]["zoom_stable"]
    assert report["exposure"]["legacy_zoom_spread"] > 0.0
    assert (
        report["zoom_colors"]["0.5"]
        == report["zoom_colors"]["1.0"]
        == report["zoom_colors"]["2.0"]
    )
    assert report["legacy_zoom_colors"]["0.5"] != report["legacy_zoom_colors"]["1.0"]


def test_determinism_and_light_order(scene):
    report = mod.determinism_sprite2d(scene)
    assert report["deterministic"]
    assert report["stable"]
    assert report["order_independent"]


def test_shade_covers_overflow_lights(scene):
    report = mod.shade_sprite2d(scene)
    assert report["coverage"] == 1.0
    assert report["overflow"]
    for sprite in report["sprites"]:
        lit = {entry["light"] for entry in sprite["lights"]}
        assert lit == {light["id"] for light in scene["lights"]}


def test_audit_claims_are_true(scene):
    report = mod.audit_sprite2d(scene)
    assert report["fixed"]
    assert report["validation"]["passed"]
    assert len(report["defects"]) == 6
    assert all(defect["fixed"] for defect in report["defects"])
    assert report["defects"][0]["before"]["normal_jumps"]


def test_editing_ambient_changes_shading(scene):
    edited = copy.deepcopy(scene)
    edited["ambient"] = [0.5, 0.5, 0.5]
    a = mod.shade_sprite2d(scene)
    b = mod.shade_sprite2d(edited)
    assert a["cache_key"] != b["cache_key"]
    assert a["sprites"][0]["color"] != b["sprites"][0]["color"]


def test_editing_light_colour_changes_shading(scene):
    edited = copy.deepcopy(scene)
    edited["lights"][0]["color"] = [0.0, 0.0, 1.0]
    a = mod.shade_sprite2d(scene)
    b = mod.shade_sprite2d(edited)
    assert a["cache_key"] != b["cache_key"]
    assert a["sprites"][0]["color"] != b["sprites"][0]["color"]


def test_load_accepts_light_and_entity_and_junk():
    light = mod.load_sprite2d(
        {"position": [10.0, 10.0], "radius": 100.0, "intensity": 2.0}
    )
    assert len(light["lights"]) == 1
    entity = mod.load_sprite2d(
        {"id": "npc", "albedo_region": "npc/albedo", "normal_region": "npc/normal"}
    )
    assert entity["entities"][0]["id"] == "npc"
    assert mod.load_sprite2d(1)["_source"] == "default"
    assert mod.load_sprite2d("/no/such/file.json")["_source"] == "default"
