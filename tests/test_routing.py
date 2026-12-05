from __future__ import annotations

import pytest
from PIL import Image

from skillcir.mllm import MLLMClient, image_tokens

PROCESSOR_TOKENS = {(200, 200): 64, (640, 480): 300, (500, 333): 160, (1280, 960): 1200, (33, 1000): 90,
                    (3000, 2000): 5828, (5184, 3456): 16224, (6000, 4000): 16224, (5454, 3866): 16264,
                    (3872, 2592): 9801}

SHORT, LONG = "http://short:1/v1", "http://long:2/v1"


@pytest.mark.parametrize("size,tokens", sorted(PROCESSOR_TOKENS.items()))
def test_image_tokens_match_the_processor(size, tokens):
    assert image_tokens(*size) == tokens


def _fake_post(sent):
    def post(endpoint, payload):
        sent.append(endpoint)
        if payload.get("logprobs"):
            top = [{"token": "yes", "logprob": -0.1}, {"token": "no", "logprob": -2.4}]
            return {"choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}]}
        return {"choices": [{"message": {"content": "a dog"}}]}
    return post


@pytest.fixture()
def images(tmp_path):
    small, big = tmp_path / "small.png", tmp_path / "big.png"
    Image.new("RGB", (640, 480)).save(small)
    Image.new("RGB", (1280, 960)).save(big)
    return small, big


def test_requests_over_the_threshold_go_to_the_long_servers(images):
    small, big = images
    client = MLLMClient([SHORT], "m", cache_dir=None, long_endpoints=[LONG], long_threshold=1000)
    sent: list[str] = []
    client._post = _fake_post(sent)
    client.yes_probability("p", [small, small], key="a")
    client.yes_probability("p", [small, big], key="b")
    client.caption("s", small, "i", key="c")
    client.caption("s", big, "i", key="d")
    client.yes_probability("p", [big, big], key="e", image_mode="b64", maxside=512)
    assert sent == [SHORT, LONG, SHORT, LONG, SHORT]
    assert client.stats["long_requests"] == 2


def test_without_long_servers_nothing_moves(images):
    _, big = images
    client = MLLMClient([SHORT], "m", cache_dir=None)
    sent: list[str] = []
    client._post = _fake_post(sent)
    client.yes_probability("p", [big, big], key="a")
    client.caption("s", big, "i", key="b")
    assert sent == [SHORT, SHORT] and client.stats["long_requests"] == 0


def test_long_servers_need_a_threshold():
    with pytest.raises(ValueError):
        MLLMClient([SHORT], "m", cache_dir=None, long_endpoints=[LONG])


def test_cached_answers_do_not_depend_on_the_server(images, tmp_path):
    _, big = images
    routed = MLLMClient([SHORT], "m", cache_dir=tmp_path / "cache", long_endpoints=[LONG], long_threshold=1000)
    sent: list[str] = []
    routed._post = _fake_post(sent)
    first = routed.yes_probability("p", [big, big], key="k")
    plain = MLLMClient([SHORT], "m", cache_dir=tmp_path / "cache")
    plain._post = lambda *_: pytest.fail("expected a cache hit")
    assert sent == [LONG] and plain.yes_probability("p", [big, big], key="k") == first


def test_long_requests_do_not_hold_the_threads_of_the_others(images):
    import threading

    from skillcir.verify import VerifierPools

    small, big = images
    client = MLLMClient([SHORT], "m", cache_dir=None, long_endpoints=[LONG], long_threshold=1000)
    release = threading.Event()
    post = _fake_post([])

    def slow_long_server(endpoint, payload):
        if endpoint == LONG:
            assert release.wait(30)
        return post(endpoint, payload)

    client._post = slow_long_server
    pools = VerifierPools(client, workers=2)
    try:
        slow = [pools.submit("p", [small, big], key=f"l{i}", image_mode="file", maxside=0) for i in range(2)]
        fast = [pools.submit("p", [small, small], key=f"s{i}", image_mode="file", maxside=0) for i in range(10)]
        assert all(f.result(timeout=10) > 0.5 for f in fast)
        assert not any(f.done() for f in slow)
        release.set()
        assert all(f.result(timeout=10) > 0.5 for f in slow)
    finally:
        release.set()
        pools.shutdown()


def test_long_servers_get_their_own_timeout(monkeypatch, images):
    import skillcir.mllm as mllm

    small, big = images
    seen = []

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": "a dog"}}]}

    def fake_post(url, json, timeout):
        seen.append((url.split("/v1")[0], timeout))
        return Response()

    monkeypatch.setattr(mllm.requests, "post", fake_post)
    client = MLLMClient([SHORT], "m", cache_dir=None, long_endpoints=[LONG], long_threshold=1000)
    client.caption("s", small, "i", key="a")
    client.caption("s", big, "i", key="b")
    assert seen == [("http://short:1", 240), ("http://long:2", 900)]


def test_a_server_is_either_ordinary_or_long():
    with pytest.raises(ValueError):
        MLLMClient([SHORT, LONG], "m", cache_dir=None, long_endpoints=[LONG], long_threshold=1000)
