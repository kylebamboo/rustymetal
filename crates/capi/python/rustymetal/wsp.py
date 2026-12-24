"""Python `ctypes` bindings for `rustymetal` Weight-Space Patching (`rx_wsp_*`).

Forward-only localization and transactional surgical weight editing with generation-safe `u64`
handles, hard forward budget (`rx_status=7`), and auto-rollback on context exit / close.
Zero gradient / backward / VJP / optimizer bindings.
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    byref,
    c_char,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from enum import IntEnum
import json
import os
from typing import Any, Callable, Sequence


class WspTarget(IntEnum):
    ATTN_OUT = 0
    DENSE_MLP = 1
    SHARED_EXPERT = 2


class WspExpertTarget(IntEnum):
    MOE_DOWN = 0
    GEMMA4_MOE_DOWN = 1


class _WspColumnScore(ctypes.Structure):
    _fields_ = [
        ("layer", c_uint64),
        ("expert", c_uint64),
        ("col", c_uint64),
        ("score", c_double),
        ("has_expert", c_uint32),
        ("reserved", c_uint32),
    ]


class _WspHeadScore(ctypes.Structure):
    _fields_ = [
        ("layer", c_uint64),
        ("head", c_uint64),
        ("score", c_double),
    ]


class _WspEditOpts(ctypes.Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("reserved", c_uint32),
        ("norm_preserving", c_uint32),
        ("scalar", c_float),
        ("expert", c_uint64),
    ]


def configure_wsp_signatures(lib: ctypes.CDLL) -> None:
    u64_p = POINTER(c_uint64)
    sz_p = POINTER(c_size_t)
    f32_p = POINTER(c_float)
    f64_p = POINTER(c_double)
    u32_p = POINTER(c_uint32)
    col_p = POINTER(_WspColumnScore)
    head_p = POINTER(_WspHeadScore)

    specs = [
        ("rx_wsp_edit_opts_default", [c_void_p, c_size_t], c_int32),
        ("rx_wsp_session_new", [c_uint64, c_uint64, u64_p], c_int32),
        ("rx_wsp_session_free", [c_uint64], c_int32),
        ("rx_wsp_session_save_state", [c_uint64, c_char_p], c_int32),
        ("rx_wsp_session_load_state", [c_uint64, c_uint64, c_char_p, u64_p], c_int32),
        ("rx_wsp_forwards_remaining", [c_uint64, u64_p], c_int32),
        ("rx_wsp_snapshot", [c_uint64], c_int32),
        ("rx_wsp_rollback", [c_uint64], c_int32),
        ("rx_wsp_commit", [c_uint64], c_int32),
        (
            "rx_wsp_locate_down_proj_columns",
            [c_uint64, c_size_t, c_int32, f64_p, c_size_t, f64_p, f64_p, c_size_t, c_size_t, col_p, c_size_t, sz_p],
            c_int32,
        ),
        (
            "rx_wsp_locate_attention_heads",
            [c_uint64, c_size_t, f64_p, c_size_t, f64_p, f64_p, c_size_t, c_size_t, head_p, c_size_t, sz_p],
            c_int32,
        ),
        (
            "rx_wsp_locate_moe_expert_columns",
            [c_uint64, c_size_t, c_int32, f64_p, c_size_t, u32_p, c_size_t, u32_p, c_size_t, c_size_t, col_p, c_size_t, sz_p],
            c_int32,
        ),
        (
            "rx_wsp_apply_project_columns",
            [c_uint64, c_size_t, c_int32, sz_p, c_size_t, f32_p, c_size_t, c_void_p],
            c_int32,
        ),
        (
            "rx_wsp_apply_scale_columns",
            [c_uint64, c_size_t, c_int32, sz_p, c_size_t, c_float],
            c_int32,
        ),
        (
            "rx_wsp_apply_scale_attention_head",
            [c_uint64, c_size_t, c_size_t, c_float],
            c_int32,
        ),
        (
            "rx_wsp_set_allow_routed_experts",
            [c_uint64, c_int32],
            c_int32,
        ),
        (
            "rx_wsp_apply_project_expert_columns",
            [c_uint64, c_size_t, c_int32, sz_p, c_size_t, f32_p, c_size_t, c_void_p],
            c_int32,
        ),
        (
            "rx_wsp_apply_scale_expert_columns",
            [c_uint64, c_size_t, c_int32, c_size_t, sz_p, c_size_t, c_float],
            c_int32,
        ),
        (
            "rx_wsp_generate_greedy",
            [c_uint64, u32_p, c_size_t, c_size_t, u32_p, c_size_t, u32_p, c_size_t, sz_p],
            c_int32,
        ),
        ("rx_wsp_export_edits_json", [c_uint64, POINTER(c_char), c_size_t, sz_p], c_int32),
        (
            "rx_wsp_seed_protected_direction",
            [c_uint64, c_size_t, c_int32, f64_p, c_size_t],
            c_int32,
        ),
        (
            "rx_wsp_scale_expert_scalar",
            [c_uint64, c_size_t, c_size_t, c_float],
            c_int32,
        ),
    ]
    for fn_name, argtypes, restype in specs:
        fn = getattr(lib, fn_name)
        fn.argtypes = argtypes
        fn.restype = restype


def _nonneg(val: int, name: str) -> int:
    iv = int(val)
    if iv < 0 or iv > 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError(f"{name} must be in [0, 2^64 - 1], got {iv}")
    return iv


def _u32_array(seq: Sequence[int], name: str) -> ctypes.Array[c_uint32]:
    vals = [int(x) for x in seq]
    for v in vals:
        if v < 0 or v > 0xFFFF_FFFF:
            raise ValueError(f"{name} token id {v} out of uint32 range")
    return (c_uint32 * len(vals))(*vals)


def _size_array(seq: Sequence[int], name: str) -> ctypes.Array[c_size_t]:
    vals = [_nonneg(x, name) for x in seq]
    return (c_size_t * len(vals))(*vals)


class WeightEditSession:
    """Transactional forward-only weight-editing session (`rx_wsp_session_handle`).

    Context manager that auto-rolls back any uncommitted snapshots on `close()` / `__exit__`.
    """

    def __init__(
        self,
        model: Any,
        max_forwards: int,
        *,
        _lib_fn: Callable[[], ctypes.CDLL] | None = None,
        _check_fn: Callable[[int], None] | None = None,
    ) -> None:
        if _lib_fn is None or _check_fn is None:
            from . import _check, _lib

            _lib_fn = _lib
            _check_fn = _check
        self._lib_fn = _lib_fn
        self._check = _check_fn
        self._handle = 0
        mf = _nonneg(max_forwards, "max_forwards")
        out = c_uint64(0)
        self._check(self._lib_fn().rx_wsp_session_new(model._handle, mf, byref(out)))
        self._handle = int(out.value)

    def close(self) -> None:
        if self._handle != 0:
            h, self._handle = self._handle, 0
            self._lib_fn().rx_wsp_session_free(h)

    def __del__(self) -> None:
        if getattr(self, "_handle", 0) != 0:
            h, self._handle = self._handle, 0
            try:
                self._lib_fn().rx_wsp_session_free(h)
            except Exception:
                pass

    def __enter__(self) -> WeightEditSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def forwards_remaining(self) -> int:
        rem = c_uint64(0)
        self._check(self._lib_fn().rx_wsp_forwards_remaining(self._handle, byref(rem)))
        return int(rem.value)

    def snapshot(self) -> None:
        self._check(self._lib_fn().rx_wsp_snapshot(self._handle))

    def rollback(self) -> None:
        self._check(self._lib_fn().rx_wsp_rollback(self._handle))

    def commit(self) -> None:
        self._check(self._lib_fn().rx_wsp_commit(self._handle))

    def _make_opts(self, scalar: float = 1.0, norm_preserving: bool = False, expert: int = 0) -> _WspEditOpts:
        opts = _WspEditOpts()
        self._check(self._lib_fn().rx_wsp_edit_opts_default(byref(opts), ctypes.sizeof(opts)))
        opts.scalar = float(scalar)
        opts.norm_preserving = 1 if norm_preserving else 0
        opts.expert = _nonneg(expert, "expert")
        return opts

    def locate_down_proj_columns(
        self,
        layer: int,
        target: WspTarget,
        d_res: Sequence[float],
        mean_act_neg: Sequence[float] | None = None,
        mean_act_pos: Sequence[float] | None = None,
        top_k: int = 64,
    ) -> list[dict[str, Any]]:
        lyr = _nonneg(layer, "layer")
        tk = _nonneg(top_k, "top_k")
        c_d = (c_double * len(d_res))(*d_res)
        if mean_act_neg is None and mean_act_pos is None:
            c_neg = None
            c_pos = None
            act_len = 0
        else:
            if mean_act_neg is None or mean_act_pos is None:
                raise ValueError("mean_act_neg and mean_act_pos must both be None or both provided")
            if len(mean_act_neg) != len(mean_act_pos):
                raise ValueError(
                    f"mean_act_neg/pos length mismatch ({len(mean_act_neg)} != {len(mean_act_pos)})"
                )
            act_len = len(mean_act_neg)
            c_neg = (c_double * act_len)(*mean_act_neg)
            c_pos = (c_double * act_len)(*mean_act_pos)
        cap = max(tk, 1)
        buf = (_WspColumnScore * cap)()
        out_len = c_size_t(0)
        self._check(
            self._lib_fn().rx_wsp_locate_down_proj_columns(
                self._handle,
                lyr,
                int(target),
                c_d,
                len(d_res),
                c_neg,
                c_pos,
                act_len,
                tk,
                buf,
                cap,
                byref(out_len),
            )
        )
        return [
            {
                "layer": int(buf[i].layer),
                "expert": int(buf[i].expert) if buf[i].has_expert else None,
                "col": int(buf[i].col),
                "score": float(buf[i].score),
            }
            for i in range(out_len.value)
        ]

    def locate_attention_heads(
        self,
        layer: int,
        d_res: Sequence[float],
        neg_head_mass: Sequence[float],
        pos_head_mass: Sequence[float],
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        lyr = _nonneg(layer, "layer")
        tk = _nonneg(top_k, "top_k")
        if len(neg_head_mass) != len(pos_head_mass):
            raise ValueError(
                f"neg_head_mass/pos_head_mass length mismatch ({len(neg_head_mass)} != {len(pos_head_mass)})"
            )
        c_d = (c_double * len(d_res))(*d_res)
        c_neg = (c_double * len(neg_head_mass))(*neg_head_mass)
        c_pos = (c_double * len(pos_head_mass))(*pos_head_mass)
        cap = max(tk, 1)
        buf = (_WspHeadScore * cap)()
        out_len = c_size_t(0)
        self._check(
            self._lib_fn().rx_wsp_locate_attention_heads(
                self._handle,
                lyr,
                c_d,
                len(d_res),
                c_neg,
                c_pos,
                len(neg_head_mass),
                tk,
                buf,
                cap,
                byref(out_len),
            )
        )
        return [
            {"layer": int(buf[i].layer), "head": int(buf[i].head), "score": float(buf[i].score)}
            for i in range(out_len.value)
        ]

    def locate_moe_expert_columns(
        self,
        layer: int,
        target: WspExpertTarget,
        d_res: Sequence[float],
        neg_tokens: Sequence[int],
        pos_tokens: Sequence[int],
        top_k: int = 64,
    ) -> list[dict[str, Any]]:
        lyr = _nonneg(layer, "layer")
        tk = _nonneg(top_k, "top_k")
        c_d = (c_double * len(d_res))(*d_res)
        c_neg = _u32_array(neg_tokens, "neg_tokens")
        c_pos = _u32_array(pos_tokens, "pos_tokens")
        cap = max(tk, 1)
        buf = (_WspColumnScore * cap)()
        out_len = c_size_t(0)
        self._check(
            self._lib_fn().rx_wsp_locate_moe_expert_columns(
                self._handle,
                lyr,
                int(target),
                c_d,
                len(d_res),
                c_neg,
                len(neg_tokens),
                c_pos,
                len(pos_tokens),
                tk,
                buf,
                cap,
                byref(out_len),
            )
        )
        return [
            {
                "layer": int(buf[i].layer),
                "expert": int(buf[i].expert) if buf[i].has_expert else None,
                "col": int(buf[i].col),
                "score": float(buf[i].score),
            }
            for i in range(out_len.value)
        ]

    def apply_project_columns(
        self,
        layer: int,
        target: WspTarget,
        cols: Sequence[int],
        dir_f32: Sequence[float],
        alpha: float = 1.0,
        norm_preserving: bool = False,
    ) -> None:
        lyr = _nonneg(layer, "layer")
        c_cols = _size_array(cols, "cols")
        c_dir = (c_float * len(dir_f32))(*dir_f32)
        opts = self._make_opts(scalar=alpha, norm_preserving=norm_preserving)
        self._check(
            self._lib_fn().rx_wsp_apply_project_columns(
                self._handle, lyr, int(target), c_cols, len(cols), c_dir, len(dir_f32), byref(opts)
            )
        )

    def apply_scale_columns(
        self, layer: int, target: WspTarget, cols: Sequence[int], scale: float
    ) -> None:
        lyr = _nonneg(layer, "layer")
        c_cols = _size_array(cols, "cols")
        self._check(
            self._lib_fn().rx_wsp_apply_scale_columns(
                self._handle, lyr, int(target), c_cols, len(cols), float(scale)
            )
        )

    def apply_scale_attention_head(self, layer: int, head: int, scale: float) -> None:
        lyr = _nonneg(layer, "layer")
        hd = _nonneg(head, "head")
        self._check(
            self._lib_fn().rx_wsp_apply_scale_attention_head(self._handle, lyr, hd, float(scale))
        )

    def apply_project_expert_columns(
        self,
        layer: int,
        target: WspExpertTarget,
        expert: int,
        cols: Sequence[int],
        dir_f32: Sequence[float],
        alpha: float = 1.0,
        norm_preserving: bool = False,
    ) -> None:
        lyr = _nonneg(layer, "layer")
        c_cols = _size_array(cols, "cols")
        c_dir = (c_float * len(dir_f32))(*dir_f32)
        opts = self._make_opts(scalar=alpha, norm_preserving=norm_preserving, expert=expert)
        self._check(
            self._lib_fn().rx_wsp_apply_project_expert_columns(
                self._handle, lyr, int(target), c_cols, len(cols), c_dir, len(dir_f32), byref(opts)
            )
        )

    def apply_scale_expert_columns(
        self,
        layer: int,
        target: WspExpertTarget,
        expert: int,
        cols: Sequence[int],
        scale: float,
    ) -> None:
        lyr = _nonneg(layer, "layer")
        exp = _nonneg(expert, "expert")
        c_cols = _size_array(cols, "cols")
        self._check(
            self._lib_fn().rx_wsp_apply_scale_expert_columns(
                self._handle, lyr, int(target), exp, c_cols, len(cols), float(scale)
            )
        )

    def generate_greedy(
        self, prompt: Sequence[int], max_new_tokens: int, stop_tokens: Sequence[int] = ()
    ) -> list[int]:
        mnt = _nonneg(max_new_tokens, "max_new_tokens")
        c_pr = _u32_array(prompt, "prompt")
        c_st = _u32_array(stop_tokens, "stop_tokens")
        cap = max(mnt, 1)
        out_buf = (c_uint32 * cap)()
        out_len = c_size_t(0)
        self._check(
            self._lib_fn().rx_wsp_generate_greedy(
                self._handle,
                c_pr,
                len(prompt),
                mnt,
                c_st,
                len(stop_tokens),
                out_buf,
                cap,
                byref(out_len),
            )
        )
        return [int(out_buf[i]) for i in range(out_len.value)]

    def edits_json(self) -> dict[str, Any]:
        need = c_size_t(0)
        self._check(self._lib_fn().rx_wsp_export_edits_json(self._handle, None, 0, byref(need)))
        buf = (c_char * max(need.value + 1, 1))()
        self._check(
            self._lib_fn().rx_wsp_export_edits_json(self._handle, buf, need.value + 1, byref(need))
        )
        return json.loads(ctypes.string_at(buf, need.value).decode("utf-8"))

    def seed_protected_direction(
        self,
        layer: int,
        target: WspTarget,
        dir_f64: Sequence[float],
    ) -> None:
        lyr = _nonneg(layer, "layer")
        vals = [float(x) for x in dir_f64]
        if len(vals) == 0:
            raise ValueError("dir_f64 must be non-empty")
        c_dir = (c_double * len(vals))(*vals)
        self._check(
            self._lib_fn().rx_wsp_seed_protected_direction(
                self._handle, lyr, int(target), c_dir, len(vals)
            )
        )

    def set_allow_routed_experts(self, allow: bool) -> None:
        self._check(
            self._lib_fn().rx_wsp_set_allow_routed_experts(self._handle, 1 if allow else 0)
        )

    def scale_expert_scalar(self, layer: int, expert: int, scale: float) -> None:
        lyr = _nonneg(layer, "layer")
        exp = _nonneg(expert, "expert")
        self._check(
            self._lib_fn().rx_wsp_scale_expert_scalar(self._handle, lyr, exp, float(scale))
        )

    def save_state(self, path: str | os.PathLike[str]) -> None:
        raw_path = os.fsencode(path)
        self._check(self._lib_fn().rx_wsp_session_save_state(self._handle, raw_path))

    @classmethod
    def load_state(
        cls,
        model: Any,
        path: str | os.PathLike[str],
        max_forwards: int = 25,
        *,
        _lib_fn: Callable[[], ctypes.CDLL] | None = None,
        _check_fn: Callable[[int], None] | None = None,
    ) -> WeightEditSession:
        if _lib_fn is None or _check_fn is None:
            from . import _check, _lib

            _lib_fn = _lib
            _check_fn = _check
        mf = _nonneg(max_forwards, "max_forwards")
        raw_path = os.fsencode(path)
        out = c_uint64(0)
        _check_fn(_lib_fn().rx_wsp_session_load_state(model._handle, mf, raw_path, byref(out)))
        inst = cls.__new__(cls)
        inst._lib_fn = _lib_fn
        inst._check = _check_fn
        inst._handle = int(out.value)
        return inst


WspSession = WeightEditSession
