"""The page recognises ZeroGPU's own refusal, built from the installed ``spaces`` (the zero stack): the real
``spaces.zero.client.allow`` run against a pool that answers 403, its AssertionError formatted as the worker does
(``spaces.zero.wrappers._protocol.Raise.of``) and wrapped in the real ``ZeroGPUTaskException`` the page's process
receives; :func:`space.app.worker_refused` must say yes to it and no to an assertion of the app's own. tests/test_gpu_handoff_retry.py
uses a stand-in of the same shape where ``spaces`` is not installed.

    python tools/check_zero_handoff.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    import httpx
    import spaces                                            # noqa: F401  (before torch, as ZeroGPU requires)
    from spaces.zero import client
    from spaces.zero.errors import ZeroGPUTaskException
    from spaces.zero.wrappers._protocol import Raise
    from space import app as A

    class Pool:
        def allow(self, allow_token, pid):
            return httpx.codes.FORBIDDEN                     # the pool refuses the handoff
    client.api_client = lambda: Pool()
    try:
        client.allow("token")
    except AssertionError as e:
        raised = Raise.of(e)
    else:
        raise SystemExit("client.allow accepted a refusal")
    received = ZeroGPUTaskException(message=type(raised.exception).__name__, exception=raised.exception, traceback=raised.traceback)
    assert A.worker_refused(received), f"not recognised:\n{raised.traceback}"
    own = Raise.of(AssertionError("an assertion of the app's own"))
    assert not A.worker_refused(ZeroGPUTaskException(message="AssertionError", exception=own.exception, traceback=own.traceback))
    import importlib.metadata as md
    print(f"spaces {md.version('spaces')}: the refusal of client.allow is recognised, the app's own assertion is not")


if __name__ == "__main__":
    main()
