from keyframe_studio.render.proxy import ProxyRenderer
from keyframe_studio.workspace import create_sample_project


def test_proxy_renderer_outputs_images():
    bundle = create_sample_project()
    renderer = ProxyRenderer(width=640, height=360)
    artifacts = renderer.render(bundle.keyframe)

    assert artifacts.preview.size == (640, 360)
    assert artifacts.pose.size == (640, 360)
    assert artifacts.layout.size == (640, 360)
    assert artifacts.depth.size == (640, 360)
    assert artifacts.actor_mask.size == (640, 360)
    assert artifacts.ground_mask.size == (640, 360)
    assert artifacts.background_mask.size == (640, 360)

    payload = artifacts.as_png_bytes()
    assert payload["preview"].startswith(b"\x89PNG")
    assert payload["layout"].startswith(b"\x89PNG")
    assert payload["actor_mask"].startswith(b"\x89PNG")
