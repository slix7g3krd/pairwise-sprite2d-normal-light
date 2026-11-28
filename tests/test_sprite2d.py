import pytest
import graphics.sprite2d as mod

CASES = [
    ("s2l_atlas_page_binding", (1,)),
    ("s2l_world_space_attenuation", (1,)),
    ("s2l_silhouette_generation", (1,)),
    ("s2l_light_priority", (1,)),
    ("s2l_cache_key_full", (1,)),
    ("s2l_overlimit_fallback", (1,)),
    ("s2l_sprite_light_graph", (1,)),
    ("load_sprite2d", (1,)),
    ("shade_sprite2d", (1,)),
    ("present_sprite2d", (1,)),
    ("validate_sprite2d", (1,)),
    ("metrics_sprite2d", (1,)),
    ("audit_sprite2d", (1,)),
    ("fallback_sprite2d", (1,)),
    ("determinism_sprite2d", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
