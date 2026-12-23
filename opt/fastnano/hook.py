# SPDX-License-Identifier: Apache-2.0
"""Arm the fastnano overlay so it installs itself right after oMLX finishes loading a mistral_large5 checkpoint."""
import logging
import os

logger = logging.getLogger("fastnano")


def _arm_prefill_step():
    """FASTNANO_PREFILL_STEP=n: prompt-processing chunk of n tokens instead of the scheduler's 2048 (every chunk reads all
    512 routed experts of all 28 MoE layers once, ~48 GB, so wider chunks spend less time per token on those reads).
    The paged prefix cache takes the same value as its block size."""
    step = int(os.environ.get("FASTNANO_PREFILL_STEP", "0") or 0)
    if step <= 0:
        return
    from omlx import scheduler as S

    if getattr(S.SchedulerConfig, "_fastnano_step", None):
        return
    orig = S.SchedulerConfig.__init__

    def init(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        if "prefill_step_size" not in kwargs and self.prefill_step_size == 2048:
            self.prefill_step_size = step

    S.SchedulerConfig.__init__ = init
    S.SchedulerConfig._fastnano_step = step
    logger.info("fastnano: prompt-processing step %d tokens", step)


def arm():
    from omlx.patches.mistral_large5 import language as L

    try:
        _arm_prefill_step()
    except Exception:
        logger.exception("fastnano: could not set the prompt-processing step; using the default")

    if getattr(L.LanguageModel, "_fastnano_armed", False):
        return
    orig = L.LanguageModel.configure_mtp

    def configure_mtp(self, *args, **kwargs):
        result = orig(self, *args, **kwargs)
        if os.environ.get("FASTNANO", "1") != "0" and os.environ.get("FASTNANO_OVERLAY", "1") != "0":
            try:
                from . import overlay
                overlay.install(self, verbose=True)
            except Exception:  # never take the server down because of the overlay
                logger.exception("fastnano overlay failed to install; running stock kernels")
        if os.environ.get("FASTNANO", "1") != "0" and os.environ.get("FASTNANO_RUNTIME", "1") != "0":
            try:
                from . import runtime
                runtime.install(self)
            except Exception:
                logger.exception("fastnano runtime failed to install; running the stock loop")
        return result

    L.LanguageModel.configure_mtp = configure_mtp
    L.LanguageModel._fastnano_armed = True
    mode = os.environ.get("FASTNANO_MINP", "1")
    if mode != "0":
        from . import minp
        minp.install(verify=True, draft=(mode != "verify"))
