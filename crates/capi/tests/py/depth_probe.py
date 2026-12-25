"""Python consumer for crates/capi/tests/abi/depth_probe.rs.

Verifies `LlamaModel.inkling2_loop_depth_nlls` 0-ULP IEEE-754 bit parity against Rust
`rustymetal::nn::inkling2_loop_depth_nlls` across `mask=None`, bool masks, 0/1 masks,
`num_passes > 16` auto-grow retry, and fail-closed `RustyMetalError` status mapping.
"""

import struct
import sys

import rustymetal as rx

TOKENS = [3, 7, 11, 5, 19, 2]
PARTIAL_BOOL = [False, True, False, True, True]
PARTIAL_INT = [0, 1, 0, 1, 1]
PARTIAL_NONZERO = [0, 2, 0, 256, 1]


def f32_bits(vals: list[float]) -> list[int]:
    return [struct.unpack("<I", struct.pack("<f", x))[0] for x in vals]


def expect_error(fn, expected_status: rx.Status, substr: str) -> None:
    try:
        fn()
        raise AssertionError(f"expected RustyMetalError({expected_status!r}, {substr!r})")
    except rx.RustyMetalError as exc:
        assert exc.status == expected_status, (
            f"expected status {expected_status!r} ({int(expected_status)}), got {exc.status}: {exc.message}"
        )
        assert substr in exc.message, f"missing {substr!r} in {exc.message!r}"


def main() -> None:
    ink2_dir, ink2_deep_dir, dense_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    expected_all, expected_partial, expected_deep = (
        [int(x) for x in s.split(",") if x] for s in sys.argv[4:7]
    )

    assert "Status" in rx.__all__
    assert (
        rx.Status.OK == 0
        and rx.Status.INVALID_ARGUMENT == 1
        and rx.Status.FORMAT == 2
        and rx.Status.IO == 3
        and rx.Status.UNSUPPORTED == 4
        and rx.Status.INTERNAL == 5
        and rx.Status.INVALID_HANDLE == 6
        and rx.Status.BUDGET_EXCEEDED == 7
    )

    ink2_gpu = rx.LlamaModel.load_safetensors(ink2_dir, rx.Device.GPU)
    ink2_cpu = rx.LlamaModel.load_safetensors(ink2_dir, rx.Device.CPU)
    ink2_deep = rx.LlamaModel.load_safetensors(ink2_deep_dir, rx.Device.GPU)
    dense = rx.LlamaModel.load_safetensors(dense_dir, rx.Device.GPU)
    try:
        for label, model in (("GPU", ink2_gpu), ("CPU", ink2_cpu)):
            nlls_none = model.inkling2_loop_depth_nlls(TOKENS)
            assert len(nlls_none) == 3, f"{label}: unexpected len {len(nlls_none)}"
            assert f32_bits(nlls_none) == expected_all, f"{label} mask=None bit mismatch"

            nlls_all_bool = model.inkling2_loop_depth_nlls(TOKENS, mask=[True] * (len(TOKENS) - 1))
            assert f32_bits(nlls_all_bool) == expected_all, f"{label} all-True mask bit mismatch"

            nlls_bool = model.inkling2_loop_depth_nlls(TOKENS, mask=PARTIAL_BOOL)
            assert f32_bits(nlls_bool) == expected_partial, f"{label} bool mask bit mismatch"

            nlls_int = model.inkling2_loop_depth_nlls(TOKENS, mask=PARTIAL_INT)
            assert f32_bits(nlls_int) == expected_partial, f"{label} 0/1 mask bit mismatch"

            # Values >= 256 must stay truthy rather than truncating mod 256 to 0.
            nlls_nonzero = model.inkling2_loop_depth_nlls(TOKENS, mask=PARTIAL_NONZERO)
            assert f32_bits(nlls_nonzero) == expected_partial, f"{label} nonzero mask bit mismatch"

        # Auto-grow retry when num_passes (18) exceeds initial out_cap (16).
        nlls_deep = ink2_deep.inkling2_loop_depth_nlls(TOKENS)
        assert len(nlls_deep) == 18, f"expected 18 depths, got {len(nlls_deep)}"
        assert f32_bits(nlls_deep) == expected_deep, "num_passes=18 retry bit mismatch"

        # Fail-closed refusals.
        expect_error(
            lambda: dense.inkling2_loop_depth_nlls(TOKENS),
            rx.Status.UNSUPPORTED,
            "Inkling 2 looped",
        )
        expect_error(
            lambda: ink2_gpu.inkling2_loop_depth_nlls([]),
            rx.Status.INVALID_ARGUMENT,
            "tokens_len >= 2",
        )
        expect_error(
            lambda: ink2_gpu.inkling2_loop_depth_nlls([1]),
            rx.Status.INVALID_ARGUMENT,
            "tokens_len >= 2",
        )
        expect_error(
            lambda: ink2_gpu.inkling2_loop_depth_nlls(TOKENS, mask=[]),
            rx.Status.INVALID_ARGUMENT,
            "mask_len 0 != tokens_len - 1",
        )
        expect_error(
            lambda: ink2_gpu.inkling2_loop_depth_nlls(TOKENS, mask=[True, False]),
            rx.Status.INVALID_ARGUMENT,
            "mask_len 2 != tokens_len - 1",
        )
        expect_error(
            lambda: ink2_gpu.inkling2_loop_depth_nlls(TOKENS, mask=[False] * (len(TOKENS) - 1)),
            rx.Status.INVALID_ARGUMENT,
            "no target tokens",
        )
        expect_error(
            lambda: ink2_gpu.inkling2_loop_depth_nlls(TOKENS, mask=[0] * (len(TOKENS) - 1)),
            rx.Status.INVALID_ARGUMENT,
            "no target tokens",
        )
    finally:
        dense.close()
        ink2_deep.close()
        ink2_cpu.close()
        ink2_gpu.close()

    print("ok")


if __name__ == "__main__":
    main()
