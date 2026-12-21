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
    model_dir = sys.argv[1]
    model = rx.LlamaModel.load_safetensors(model_dir, rx.Device.GPU)
    prompt = [1, 4, 7]
    base_bits = forward_bits(model, prompt)

    with rx.WeightEditSession(model, max_forwards=1) as sess:
        assert sess.forwards_remaining == 1
        d_res = [1.0 if i % 2 == 0 else -0.5 for i in range(model.hidden_size)]
        located = sess.locate_down_proj_columns(0, rx.WspTarget.DENSE_MLP, d_res, top_k=3)
        assert len(located) == 3

        sess.snapshot()
        sess.apply_project_columns(0, rx.WspTarget.DENSE_MLP, [located[0]["col"]], d_res, alpha=1.0)
        edit_bits = forward_bits(model, prompt)
        assert edit_bits != base_bits

        report = sess.edits_json()
        assert report["edit_count"] == 1
        assert report["unique_weights_edited"] == model.hidden_size

        for bad_call in (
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

        gen = sess.generate_greedy(prompt, max_new_tokens=4)
        assert len(gen) == 4
        assert sess.forwards_remaining == 0

        try:
            sess.generate_greedy(prompt, max_new_tokens=4)
            raise AssertionError("expected budget exhaustion")
        except rx.RustyMetalError as exc:
            assert exc.status == 7, f"expected status 7, got {exc.status}"
            assert "forward budget exhausted" in exc.message

    # Context exit auto-rolled back the uncommitted snapshot!
    assert forward_bits(model, prompt) == base_bits
    model.close()


if __name__ == "__main__":
    main()
