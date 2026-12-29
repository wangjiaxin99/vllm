# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve GLM-5.4 Quark quantization settings by checkpoint module name.

Quark configs name modules the way the checkpoint stores them (`exclude`,
`layer_quant_config`), while the model is built from effective slots (and nests
the MTP decoder layer one level deeper), so the module name is translated at
lookup time. Other quantization methods are returned unchanged: the shared
config expansion rewrites their per-layer lists into slot names.
"""

from __future__ import annotations

import copy
import functools
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING

import regex as re

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.models.glm_loop.common.layout import GlmLoopLayout

_LAYER_INDEX_RE = re.compile(r"(?:^|(?<=\.))layers\.(\d+)(?=\.|$)")
_MTP_BLOCK_RE = re.compile(r"(?<=layers\.\d+)\.mtp_block(?=\.|$)")
# Every QuantizationConfig entry point that is given a module name.
_LOOKUPS = ("get_quant_method", "get_quant_method_target", "get_kv_cache_dtype")


def slot_to_checkpoint_name(name: str, layout: GlmLoopLayout) -> str:
    """Replace the effective slot in `name` with its physical layer."""
    return _LAYER_INDEX_RE.sub(
        lambda m: f"layers.{layout.effective_to_physical[int(m.group(1))]}",
        name,
        count=1,
    )


def mtp_to_checkpoint_name(name: str, model_config: ModelConfig) -> str:
    """Drop the draft-only `mtp_block` level and add the target's namespace."""
    nested = model_config.hf_config is not model_config.hf_text_config
    name = _MTP_BLOCK_RE.sub("", name, count=1)
    return f"language_model.{name}" if nested else name


def with_checkpoint_names(
    quant_config: QuantizationConfig | None, to_checkpoint_name: Callable[[str], str]
) -> QuantizationConfig | None:
    """Return a view of `quant_config` whose lookups translate module names.

    The lookups run on the original config, so nested lookups are translated only
    once and the original stays usable for other models (e.g. the MTP draft).
    """
    if quant_config is None or quant_config.get_name() != "quark":
        return quant_config
    base = getattr(quant_config, "_checkpoint_named_base", quant_config)
    view = copy.copy(base)
    view._checkpoint_named_base = base
    for lookup in _LOOKUPS:
        method = getattr(base, lookup, None)
        if method is not None:
            setattr(view, lookup, _translate_prefix(method, to_checkpoint_name))
    return view


def _translate_prefix(method: Callable, to_checkpoint_name: Callable[[str], str]):
    signature = inspect.signature(method)

    @functools.wraps(method)
    def lookup(*args, **kwargs):
        call = signature.bind(*args, **kwargs)
        call.arguments["prefix"] = to_checkpoint_name(call.arguments["prefix"])
        return method(*call.args, **call.kwargs)

    return lookup
