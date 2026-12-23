import json
import math
from pathlib import Path
import sys
import rustymetal as rx


def forward_bits(model: rx.LlamaModel, toks: list[int]) -> list[int]:
    cache = model.new_cache()
    try:
        arr = model.forward(toks, cache, last_only=True)
        try:
            return arr.to_bits()
        finally:
            arr.close()
    finally:
        cache.close()


def main() -> None:
    dense_dir = sys.argv[1]
    g4_dir = sys.argv[2]
    state_dir = Path(sys.argv[3])
    prompt = [1, 4, 7]

    assert rx.WspSession is rx.WeightEditSession
    assert "WspSession" in rx.__all__

    # 1. Dense model: locate, seed_protected_direction, refusal checks, budget & auto-rollback.
    model = rx.LlamaModel.load_safetensors(dense_dir, rx.Device.GPU)
    base_bits = forward_bits(model, prompt)
    live_cache = model.new_cache()

    with rx.WeightEditSession(model, max_forwards=1) as sess:
        assert sess.forwards_remaining == 1
        d_res = [1.0 if i % 2 == 0 else -0.5 for i in range(model.hidden_size)]

        # Python ValueError checks for empty dir_f64 & negative indices.
        for bad_call in (
            lambda: sess.seed_protected_direction(0, rx.WspTarget.DENSE_MLP, []),
            lambda: sess.seed_protected_direction(-1, rx.WspTarget.DENSE_MLP, d_res),
            lambda: sess.scale_expert_scalar(-1, 0, 0.5),
            lambda: sess.scale_expert_scalar(0, -1, 0.5),
            lambda: sess.locate_down_proj_columns(0, rx.WspTarget.DENSE_MLP, d_res, [1.0, 2.0], [1.0]),
            lambda: sess.locate_down_proj_columns(1 << 65, rx.WspTarget.DENSE_MLP, d_res),
            lambda: sess.locate_attention_heads(0, d_res, [0.5, 0.5], [0.5]),
            lambda: sess.generate_greedy(prompt, max_new_tokens=-1),
        ):
            try:
                bad_call()
                raise AssertionError("expected ValueError for invalid Python bounds")
            except ValueError:
                pass

        # CAPI status refusals for bad target, NaN, wrong len, zero vector, and non-Gemma-4 scale_expert_scalar.
        for fn, want_status, substr in (
            (
                lambda: sess.seed_protected_direction(0, rx.WspTarget.ATTN_OUT, d_res),
                1,
                "rx_wsp_seed_protected_direction: target must be RX_WSP_TARGET_DENSE_MLP (1), got 0",
            ),
            (
                lambda: sess.seed_protected_direction(0, rx.WspTarget.DENSE_MLP, [math.nan] * model.hidden_size),
                1,
                "dir_f64 contains non-finite double",
            ),
            (
                lambda: sess.seed_protected_direction(0, rx.WspTarget.DENSE_MLP, [1.0] * (model.hidden_size - 1)),
                1,
                "seed_protected_ffn_direction: direction length",
            ),
            (
                lambda: sess.seed_protected_direction(0, rx.WspTarget.DENSE_MLP, [0.0] * model.hidden_size),
                1,
                "seed_protected_ffn_direction: direction must be finite and non-zero",
            ),
            (
                lambda: sess.scale_expert_scalar(0, 0, math.inf),
                1,
                "scale must be finite, got inf",
            ),
            (
                lambda: sess.scale_expert_scalar(0, 0, 0.5),
                4,
                "ScaleExpertScalar requires a Gemma 4 model",
            ),
        ):
            try:
                fn()
                raise AssertionError(f"expected RustyMetalError({want_status}, {substr!r})")
            except rx.RustyMetalError as exc:
                assert exc.status == want_status, f"got {exc.status}: {exc.message}"
                assert substr in exc.message, f"missing {substr!r} in {exc.message!r}"

        # Seed inside snapshot: preserves live KvCache epoch & 0 budget, then unwinds on rollback.
        sess.snapshot()
        sess.seed_protected_direction(0, rx.WspTarget.DENSE_MLP, d_res)
        assert sess.forwards_remaining == 1
        arr = model.forward(prompt, live_cache, last_only=True)
        arr.close()
        live_cache.close()
        sess.rollback()
        # Re-seeding identical vector succeeds because rollback unwound the seed!
        sess.snapshot()
        sess.seed_protected_direction(0, rx.WspTarget.DENSE_MLP, d_res)

        located = sess.locate_down_proj_columns(0, rx.WspTarget.DENSE_MLP, d_res, top_k=3)
        assert len(located) == 3
        sess.apply_project_columns(0, rx.WspTarget.DENSE_MLP, [located[0]["col"]], d_res, alpha=1.0)
        edit_bits = forward_bits(model, prompt)
        assert edit_bits != base_bits

        report = sess.edits_json()
        assert report["edit_count"] == 1
        assert report["unique_weights_edited"] == model.hidden_size

        gen = sess.generate_greedy(prompt, max_new_tokens=4)
        assert len(gen) == 4
        assert sess.forwards_remaining == 0

        try:
            sess.generate_greedy(prompt, max_new_tokens=4)
            raise AssertionError("expected budget exhaustion")
        except rx.RustyMetalError as exc:
            assert exc.status == 7, f"expected status 7, got {exc.status}"
            assert "forward budget exhausted" in exc.message

    assert forward_bits(model, prompt) == base_bits
    model.close()

    # 2. Freshly loaded BF16 Gemma 4: scale_expert_scalar before any forward + 0-ULP rollback.
    g4 = rx.LlamaModel.load_safetensors(g4_dir, rx.Device.GPU)
    stale_cache = g4.new_cache()
    with rx.WeightEditSession(g4, max_forwards=2) as gs:
        gs.snapshot()
        # Layer 1 has BF16 router.per_expert_scale on disk: works immediately on fresh load!
        gs.scale_expert_scalar(1, 0, 0.25)
        assert gs.forwards_remaining == 2
        try:
            g4.forward(prompt, stale_cache, last_only=True)
            raise AssertionError("expected stale KV cache error after scale_expert_scalar")
        except rx.RustyMetalError as exc:
            assert exc.status == 1 and "stale KV cache" in exc.message
        stale_cache.close()
        gs.rollback()

        g4_base = forward_bits(g4, prompt)
        gs.snapshot()
        gs.scale_expert_scalar(0, 1, 1.0)
        assert forward_bits(g4, prompt) == g4_base, "scale == 1.0 must be a raw-bit no-op"
        gs.scale_expert_scalar(0, 0, 0.0)
        gs.scale_expert_scalar(1, 1, 0.0)
        assert forward_bits(g4, prompt) != g4_base
        j = gs.edits_json()
        assert j["schema_version"] == 2
        assert any(op["op_kind"] == "scale_expert_scalar" for op in j["ops"])
        gs.rollback()
        assert forward_bits(g4, prompt) == g4_base

        # Leave an uncommitted snapshot to test auto-rollback on context exit.
        gs.snapshot()
        gs.seed_protected_direction(0, rx.WspTarget.DENSE_MLP, [1.0] * g4.hidden_size)
        gs.scale_expert_scalar(0, 2, 0.0)

    assert forward_bits(g4, prompt) == g4_base
    g4.close()

    # 3. Slice 1 Python save_state / WeightEditSession.load_state round-trip & refusals.
    py_state = state_dir / "py_session.json"
    m1 = rx.LlamaModel.load_safetensors(dense_dir, rx.Device.GPU)
    m1_base = forward_bits(m1, prompt)
    with rx.WeightEditSession(m1, max_forwards=4) as s1:
        d_res = [1.0 if i % 2 == 0 else -0.5 for i in range(m1.hidden_size)]
        s1.snapshot()
        s1.seed_protected_direction(0, rx.WspTarget.DENSE_MLP, d_res)
        s1.apply_project_columns(0, rx.WspTarget.DENSE_MLP, [0, 3], d_res, alpha=1.0)
        try:
            s1.save_state(py_state)
            raise AssertionError("expected save_state refusal while snapshot open")
        except rx.RustyMetalError as exc:
            assert exc.status == 1 and "uncommitted snapshot" in exc.message
        s1.commit()
        m1_edited = forward_bits(m1, prompt)
        assert m1_edited != m1_base
        s1.save_state(py_state)
    m1.close()

    m2 = rx.LlamaModel.load_safetensors(dense_dir, rx.Device.GPU)
    stale = m2.new_cache()
    with rx.WeightEditSession.load_state(m2, py_state, max_forwards=4) as s2:
        assert s2.forwards_remaining == 4
        try:
            m2.forward(prompt, stale, last_only=True)
            raise AssertionError("expected stale KV cache after load_state")
        except rx.RustyMetalError as exc:
            assert exc.status == 1 and "stale KV cache" in exc.message
        stale.close()
        assert forward_bits(m2, prompt) == m1_edited
        try:
            s2.seed_protected_direction(0, rx.WspTarget.DENSE_MLP, d_res)
            raise AssertionError("expected collinearity refusal on restored protected basis")
        except rx.RustyMetalError as exc:
            assert exc.status == 1 and "collinear with protected basis" in exc.message

    # Double load onto dirty model refused.
    try:
        rx.WeightEditSession.load_state(m2, py_state, max_forwards=4)
        raise AssertionError("expected dirty model refusal on second load_state")
    except rx.RustyMetalError as exc:
        assert exc.status == 1 and "already-edited model" in exc.message
    m2.close()

    # Mid-replay failure rolls back 0-ULP.
    bad_doc = json.loads(py_state.read_text(encoding="utf-8"))
    bad_doc["ops"].append(
        {
            "op_kind": "scale_columns",
            "layer": 0,
            "target_kind": "dense_mlp",
            "safetensors_tensor_name": "model.layers.0.mlp.down_proj.weight",
            "gguf_tensor_name": "blk.0.ffn_down.weight",
            "cols": [9999],
            "scale_bits": 1056964608,
        }
    )
    bad_state = state_dir / "py_bad_replay.json"
    bad_state.write_text(json.dumps(bad_doc), encoding="utf-8")
    m3 = rx.LlamaModel.load_safetensors(dense_dir, rx.Device.GPU)
    try:
        rx.WeightEditSession.load_state(m3, bad_state, max_forwards=4)
        raise AssertionError("expected mid-replay error")
    except rx.RustyMetalError as exc:
        assert exc.status == 1
    assert forward_bits(m3, prompt) == m1_base
    m3.close()

    # Inkling 2 resume via rx_wsp_session_load_state must detach all float WSP targets so editing a
    # layer/target untouched in round 1 succeeds without mapped-file exclusivity refusal.
    if len(sys.argv) >= 5:
        ink2_dir = Path(sys.argv[4])
        ink_state = state_dir / "py_ink2_session.json"
        ink_prompt = [1, 2, 3]
        ink1 = rx.LlamaModel.load_safetensors(ink2_dir, rx.Device.GPU)
        with rx.WeightEditSession(ink1, max_forwards=4) as is1:
            is1.apply_scale_columns(0, rx.WspTarget.ATTN_OUT, [0, 1], 0.5)
            ink1_r1 = forward_bits(ink1, ink_prompt)
            is1.save_state(ink_state)
        ink1.close()

        ink2 = rx.LlamaModel.load_safetensors(ink2_dir, rx.Device.GPU)
        with rx.WeightEditSession.load_state(ink2, ink_state, max_forwards=4) as is2:
            assert forward_bits(ink2, ink_prompt) == ink1_r1
            # Layer 1 was untouched in round 1; must be detached and editable after load_state!
            is2.apply_scale_columns(1, rx.WspTarget.ATTN_OUT, [0, 1], 0.25)
            ink2_r2 = forward_bits(ink2, ink_prompt)
            assert ink2_r2 != ink1_r1
        ink2.close()


if __name__ == "__main__":
    main()
