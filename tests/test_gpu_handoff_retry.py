"""ZeroGPU's refusal to hand a GPU to the worker it forked (the AssertionError of ``spaces/zero/client.py``'s ``allow``,
raised while the worker initialises, before the app's code ran and before a GPU was in use) is retried ONCE by the run
button; a second refusal reaches the visitor as "GPU pool busy, try again". Nothing else is retried.

The refusal reaches the page's process as ``spaces``' ``ZeroGPUTaskException`` (``.exception`` the worker's error,
``.detail["traceback"]`` its formatted traceback); a stand-in of that class and of that traceback, as ``spaces`` 0.53.0
formats them, is used here (tools/check_zero_handoff.py builds both from the real ``spaces`` where it is installed)."""
import pytest

from space import app as A

REFUSED_TRACEBACK = '''Traceback (most recent call last):
  File "/usr/local/lib/python3.10/site-packages/spaces/zero/wrappers/_worker.py", line 221, in initialize
    client.allow(self.allow_token)
  File "/usr/local/lib/python3.10/site-packages/spaces/zero/client.py", line 271, in allow
    assert api_client().allow(allow_token=allow_token, pid=pid) is httpx.codes.OK
AssertionError
'''


class ZeroGPUTaskException(Exception):                       # named as spaces' class is: the page recognises it by name
    def __init__(self, exception, traceback):
        super().__init__(type(exception).__name__)
        self.exception = exception
        self.detail = {"title": "ZeroGPU error", "message": type(exception).__name__, "traceback": traceback}


def refused():
    return ZeroGPUTaskException(AssertionError(), REFUSED_TRACEBACK)


def make_calls(plan):
    """A ``compute_fn`` that does ``plan[k]`` on its k-th call: an exception to raise at once, or a list of items to yield."""
    calls = []

    def compute_fn(prepared, *args):
        k = len(calls); calls.append(args)
        step = plan[k]
        if isinstance(step, BaseException):
            raise step
        yield from step
    return compute_fn, calls


def run(compute_fn):
    return list(A._retrying(compute_fn, None, ()))


def test_a_refused_handoff_is_asked_for_again_once_and_the_second_answer_is_used():
    fn, calls = make_calls([refused(), [("**stage** …", 0.5), {"payload": 1}]])
    items = run(fn)
    assert len(calls) == 2
    assert "asking again" in items[0][0] and items[1:] == [("**stage** …", 0.5), {"payload": 1}]


def test_a_second_refusal_is_the_visitors_gpu_pool_busy_message_not_an_assertion_error():
    import gradio as gr
    fn, calls = make_calls([refused(), refused(), [{"never": 1}]])
    with pytest.raises(gr.Error) as e:
        run(fn)
    assert len(calls) == 2 and e.value.message == "GPU pool busy, try again" and "AssertionError" not in str(e.value)
    assert isinstance(e.value.__cause__, ZeroGPUTaskException)


def test_an_assertion_of_the_apps_own_is_not_retried():
    own = ZeroGPUTaskException(AssertionError(), REFUSED_TRACEBACK.replace("spaces/zero/client.py", "space/pipeline.py"))
    fn, calls = make_calls([own, [{"x": 1}]])
    with pytest.raises(ZeroGPUTaskException):
        run(fn)
    assert len(calls) == 1
    plain = AssertionError("no class name of spaces' either")
    fn, calls = make_calls([plain, [{"x": 1}]])
    with pytest.raises(AssertionError):
        run(fn)
    assert len(calls) == 1


def test_a_refusal_after_the_worker_delivered_an_item_is_not_retried():
    def compute_fn(prepared, *args):
        yield ("**stage** …", 0.1)
        raise refused()
    with pytest.raises(ZeroGPUTaskException):
        run(compute_fn)


def test_the_run_button_shows_the_retry_and_finishes_when_the_second_call_works(monkeypatch):
    """run_pipeline end to end on a stubbed compute: the first call refused, the second delivers the payload."""
    seen = []
    monkeypatch.setattr(A, "_load", lambda: {"error": None, "source": object()})
    monkeypatch.setattr(A, "prepare_runs", lambda *a: {})
    monkeypatch.setattr(A, "_arrive", lambda p: p)
    monkeypatch.setattr(A, "present", lambda payload, state: ("presented", payload["compute_seconds"]))
    monkeypatch.setattr(A, "_status", lambda text: text)
    fn, calls = make_calls([refused(), [("**go** …", 0.2), {"compute_seconds": 3.0, "kernels": None}]])
    out = list(A.run_pipeline(fn, 1, 2))
    assert len(calls) == 2
    assert any("asking again" in o for o in out if isinstance(o, str)) and out[-1] == ("presented", 3.0)


def test_the_run_button_raises_the_busy_message_after_two_refusals(monkeypatch):
    import gradio as gr
    monkeypatch.setattr(A, "_load", lambda: {"error": None, "source": object()})
    monkeypatch.setattr(A, "prepare_runs", lambda *a: {})
    monkeypatch.setattr(A, "_status", lambda text: text)
    fn, calls = make_calls([refused(), refused()])
    with pytest.raises(gr.Error, match="GPU pool busy, try again"):
        list(A.run_pipeline(fn, 1, 2))
    assert len(calls) == 2
