import unittest
from itertools import product

import mlx.core as mx
import mlx_tests
import numpy as np

try:
    import torch

    has_torch = True
except ImportError:
    has_torch = False


def gated_delta_oracle(
    q,
    k,
    v,
    beta,
    g,
    scale=None,
    initial_state=None,
    output_final_state=False,
):
    """
    Reference PyTorch implementation of recurrent gated delta rule.
    Taken from: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py

    Args:
        q: [B, T, H, K]
        k: [B, T, H, K]
        v: [B, T, H, V]
        beta: [B, T, H]
        g: [B, T, H] or [B, T, H, K]    <--- Difference: with out kernel:
                                            this is expected as a log.
        scale: float, optional          <--- Difference: This is done by the
                                            qwen3_5 model.
        initial_state: [B, H, K, V], optional <- Difference: last two dimensions
                                                are transposed.
        output_final_state: bool

    Returns:
        o: [B, T, H, V]
        final_state: [B, H, K, V] if output_final_state else None
    """
    q, k, v, beta, g = map(
        lambda x: x.transpose(1, 2).contiguous().to(torch.float32), [q, k, v, beta, g]
    )
    B, H, T, K, V = *k.shape, v.shape[-1]
    o = torch.zeros(B, H, T, V).to(v)
    h = torch.zeros(B, H, K, V).to(v)
    if initial_state is not None:
        h = initial_state.to(torch.float32)
    if scale is None:
        scale = 1 / (q.shape[-1] ** 0.5)
    q = q * scale

    for i in range(T):
        b_q = q[:, :, i]
        b_k = k[:, :, i]
        b_v = v[:, :, i].clone()
        gate = g[:, :, i].exp()
        if gate.ndim == 3:
            gate = gate[..., None]
        else:
            gate = gate[..., None, None]
        h = h.clone() * gate
        b_beta = beta[:, :, i]
        b_v = b_v - (h.clone() * b_k[..., None]).sum(-2)
        b_v = b_v * b_beta[..., None]
        h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
        o[:, :, i] = torch.einsum("bhd,bhdm->bhm", b_q, h)

    if not output_final_state:
        h = None
    o = o.transpose(1, 2).contiguous()
    return o, h


def runner(dims, stream=mx.gpu, reference=True, vectorized_g=False):
    B, Hk, Hv, T, Dk, Dv = dims

    assert Hv % Hk == 0
    repeat_factor = Hv // Hk

    q = mx.random.normal(shape=(B, T, Hk, Dk))
    k = mx.random.normal(shape=(B, T, Hk, Dk))
    k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = mx.random.normal(shape=(B, T, Hv, Dv))
    g_shape = (B, T, Hv, Dk) if vectorized_g else (B, T, Hv)
    g = mx.random.uniform(shape=g_shape)
    b = mx.sigmoid(mx.random.normal(shape=(B, T, Hv)))
    h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)

    if reference:
        # Prepare reference inputs
        qpt = torch.from_numpy(np.array(q))
        kpt = torch.from_numpy(np.array(k))
        vpt = torch.from_numpy(np.array(v))
        bpt = torch.from_numpy(np.array(b))
        gpt = torch.from_numpy(np.array(g))
        h0pt = torch.from_numpy(np.array(h0)).transpose(-1, -2).contiguous()

        if repeat_factor > 1:
            qpt = qpt.repeat_interleave(repeat_factor, dim=2)
            kpt = kpt.repeat_interleave(repeat_factor, dim=2)

        out_on_py, hf_on_py = gated_delta_oracle(
            qpt,
            kpt,
            vpt,
            bpt,
            torch.log(gpt),
            scale=1.0,
            initial_state=h0pt,
            output_final_state=True,
        )

        out_on = mx.array(out_on_py.detach().cpu().numpy())  # [B, T, Hv, Dv]
        hf_on = mx.swapaxes(
            mx.array(hf_on_py.detach().cpu().numpy()), -1, -2
        )  # -> [B, Hv, Dv, Dk]
        out_ref = mx.array(out_on)
        hf_ref = mx.array(hf_on)
    else:
        # use fallback for tests once fallback is validated by setting a mask instead of
        # using the cpu
        mask = mx.ones((B, T))

        out_ref, hf_ref = mx.fast.gated_delta_update(
            q,
            k,
            v,
            g,
            b,
            initial_state=h0,
            mask=mask,
        )

    mx.eval(out_ref, hf_ref)

    out, hf = mx.fast.gated_delta_update(q, k, v, g, b, initial_state=h0, stream=stream)

    mx.eval(out, hf)
    return (out, hf), (out_ref, hf_ref)


class TestGatedDelta(mlx_tests.MLXTestCase):
    base_dims = (1, 32, 32, 1, 128, 128)
    unaligned_dims = (1, 32, 32, 33, 128, 128)
    big_batch_dims = (128, 32, 32, 16, 128, 128)
    large_t_dims = (2, 32, 32, 1111, 128, 128)
    diff_heads = (1, 16, 32, 33, 128, 128)
    diff_heads2 = (1, 16, 48, 33, 128, 128)
    unsupported_heads1 = (1, 8, 32, 33, 128, 128)
    unsupported_heads2 = (1, 24, 48, 33, 128, 128)

    fallback_dims = [unsupported_heads1, unsupported_heads2]
    gpu_dims = [
        base_dims,
        unaligned_dims,
        big_batch_dims,
        diff_heads,
        diff_heads2,
        large_t_dims,
    ]
    vjp_dims = [base_dims, unaligned_dims, diff_heads, diff_heads2]

    def test_gated_delta_invalid_shapes(self):
        q = mx.zeros((2, 3, 16, 128))
        v = mx.zeros((2, 3, 32, 128))
        g = mx.ones(v.shape[:-1])
        h0 = mx.zeros((2, 32, 128, 128))
        mask = mx.ones((2, 3), dtype=mx.bool_)
        args = (q, q, v, g, g, h0, mask)
        cases = (
            (0, r"\bq\b", [(2, 3, 16)]),
            (0, "Hv .* Hk", [(2, 3, 15, 128), (2, 3, 0, 128)]),
            (1, r"\bk\b", [
                (2, 3, 16), (1, 3, 16, 128), (2, 2, 16, 128),
                (2, 3, 8, 128), (2, 3, 16, 64),
            ]),
            (2, r"\bv\b", [(2, 3, 32), (1, 3, 32, 128), (2, 2, 32, 128)]),
            (2, "Hv .* Hk", [(2, 3, 0, 128)]),
            (3, r"\bg\b", [(2, 3), (1, 3, 32), (2, 2, 32), (2, 3, 16), (2, 3, 32, 64)]),
            (4, "beta", [(2, 3, 32, 1), (1, 3, 32), (2, 2, 32), (2, 3, 16)]),
            (5, "initial_state", [
                (2, 32, 128), (1, 32, 128, 128), (2, 16, 128, 128),
                (2, 32, 64, 128), (2, 32, 128, 64),
            ]),
            (6, "mask", [(3,), (1, 3), (2, 1), (2, 3, 1)]),
        )
        streams = (mx.cpu, mx.gpu) if mx.metal.is_available() else (mx.cpu,)
        for stream in streams:
            for index, error, shapes in cases:
                for shape in shapes:
                    with self.subTest(stream=stream, input=index, shape=shape):
                        primals = list(args)
                        primals[index] = mx.zeros(shape)
                        with self.assertRaisesRegex(ValueError, error):
                            mx.fast.gated_delta_update(*primals, stream=stream)

    def test_gated_delta_empty_sequence(self):
        q = mx.zeros((2, 0, 16, 128), dtype=mx.bfloat16)
        v = mx.zeros((2, 0, 32, 128), dtype=mx.float32)
        beta = mx.ones(v.shape[:-1])
        state = mx.broadcast_to(
            mx.arange(128, dtype=mx.float16), (2, 32, 128, 128)
        ).swapaxes(-1, -2)
        streams = (mx.cpu, mx.gpu) if mx.metal.is_available() else (mx.cpu,)
        for stream, vector, masked in product(streams, (False, True), (False, True)):
            g = mx.zeros((*beta.shape, 128) if vector else beta.shape)
            mask = mx.zeros((2, 0), dtype=mx.bool_) if masked else None
            with self.subTest(stream=stream, vector=vector, masked=masked):
                y, hf = mx.fast.gated_delta_update(
                    q, q, v, g, beta, state, mask, stream=stream
                )
                mx.eval(y, hf)
                self.assertEqual(y.shape, v.shape)
                self.assertEqual(y.dtype, q.dtype)
                self.assertEqual(hf.dtype, mx.float32)
                self.assertTrue(mx.array_equal(hf, state).item())
                _, empty_hf = mx.fast.gated_delta_update(
                    q, q, v, g, beta, stream=stream
                )
                self.assertTrue(mx.all(empty_hf == 0).item())
                with self.assertRaisesRegex(ValueError, "initial_state"):
                    mx.fast.gated_delta_update(
                        q, q, v, g, beta, state[:1], mask, stream=stream
                    )

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_gated_delta_zero_gates_across_chunks(self):
        configs = [dict(MLX_GATED_DELTA_CHUNK=8)]
        if mx.metal.is_nax_available():
            configs.append(dict(MLX_GATED_DELTA_CHUNK=16, MLX_GATED_DELTA_STAGED=0))
            configs.extend(
                dict(
                    MLX_GATED_DELTA_CHUNK=16,
                    MLX_GATED_DELTA_STAGED=1,
                    MLX_GATED_DELTA_STAGED_CHUNK=chunk,
                )
                for chunk in (16, 32)
            )
        for batch, length in product((2, 3), (8, 9, 63, 64, 65)):
            q = mx.broadcast_to(mx.arange(256) == 0, (batch, length, 16, 256))
            q = q.astype(mx.bfloat16)[..., ::2]
            k = mx.contiguous((q * 0.5).transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
            v = mx.full((batch, length, 32, 128), 0.25, dtype=mx.bfloat16)
            reset = 2 + mx.arange(batch)[:, None, None]
            pos = mx.arange(length)[None, :, None]
            g = mx.broadcast_to(mx.where(pos == reset, 0.0, 1.0), v.shape[:-1])
            state = mx.full((batch, 32, 128, 128), 2**20, dtype=mx.float32)
            args = (q, k, v, g, mx.full(g.shape, 0.5), state)
            with mx.config.scoped_update(MLX_GATED_DELTA_CHUNK=1):
                y_ref, hf_ref = mx.fast.gated_delta_update(*args, stream=mx.gpu)
                mx.eval(y_ref, hf_ref)
            for config in configs:
                with self.subTest(batch=batch, length=length, config=config):
                    with mx.config.scoped_update(**config):
                        y, hf = mx.fast.gated_delta_update(*args, stream=mx.gpu)
                        mx.eval(y, hf)
                    post_reset = pos[..., None] >= reset[..., None]
                    actual = mx.where(post_reset, y, 0)
                    expected = mx.where(post_reset, y_ref, 0)
                    self.assertEqualArray(actual, expected, atol=2e-3, rtol=0)
                    self.assertEqualArray(hf, hf_ref, atol=2e-3, rtol=0)

    @unittest.skipUnless(mx.metal.is_nax_available(), "requires NAX")
    def test_gated_delta_staged_reset_masks_overflowing_gram(self):
        shape = (1, 65, 16, 128)
        q = mx.zeros(shape, dtype=mx.bfloat16)
        k = mx.full(shape, 2.0**65, dtype=mx.bfloat16)
        v = mx.zeros((1, 65, 32, 128), dtype=mx.bfloat16)
        g = mx.zeros(v.shape[:-1])
        h0 = mx.full((1, 32, 128, 128), 2.0**65)
        for chunk in (16, 32):
            with self.subTest(chunk=chunk):
                with mx.config.scoped_update(
                    MLX_GATED_DELTA_CHUNK=16,
                    MLX_GATED_DELTA_STAGED=1,
                    MLX_GATED_DELTA_STAGED_CHUNK=chunk,
                ):
                    y, hf = mx.fast.gated_delta_update(
                        q, k, v, g, mx.ones_like(g), h0, stream=mx.gpu
                    )
                    mx.eval(y, hf)
                self.assertTrue(mx.all(y == 0).item())
                self.assertTrue(mx.all(hf == 0).item())

    @unittest.skipUnless(mx.metal.is_nax_available(), "requires NAX")
    def test_gated_delta_staged_shared_chunk(self):
        batch, length, hk, hv, d = 2, 81, 16, 32, 128
        position = mx.arange(length)[None, :, None]
        batch_index = mx.arange(batch)[:, None, None]
        key_index = mx.arange(hk)[None, None, :]
        value_head = mx.arange(hv)[None, None, :]
        feature = mx.arange(d)
        key = (position + 3 * key_index + 11 * batch_index) % d
        q = k = (key[..., None] == feature).astype(mx.bfloat16)
        value = (feature + value_head[..., None] + batch_index[..., None]) % d
        v = mx.broadcast_to(value / 128, (batch, length, hv, d)).astype(mx.bfloat16)
        g = mx.where(position == 31 + value_head % 3 + batch_index, 0.0, 1.0)
        beta = mx.full(g.shape, 0.5)
        h0 = mx.broadcast_to(value[:, 0, :, :, None] / 256, (batch, hv, d, d))

        def unaligned(x):
            data = mx.concatenate((mx.zeros((1,), dtype=x.dtype), x.flatten()))
            return data[1:].reshape(x.shape)

        def run(args, **config):
            with mx.config.scoped_update(**config):
                result = mx.fast.gated_delta_update(*args, stream=mx.gpu)
                mx.eval(*result)
                return result

        args = (q, k, v, g, beta, h0)
        expected = run(args, MLX_GATED_DELTA_CHUNK=1)
        for aligned in (True, False):
            inputs = args if aligned else (*map(unaligned, args[:3]), *args[3:])
            for chunk in (16, 32):
                with self.subTest(aligned=aligned, chunk=chunk):
                    actual = run(
                        inputs,
                        MLX_GATED_DELTA_CHUNK=16,
                        MLX_GATED_DELTA_STAGED=1,
                        MLX_GATED_DELTA_STAGED_CHUNK=chunk,
                    )
                    for result, ref in zip(actual, expected):
                        self.assertTrue(mx.array_equal(result, ref).item())

    @unittest.skipUnless(mx.metal.is_nax_available(), "requires NAX")
    def test_gated_delta_staged_bfloat16_vjp(self):
        rng = mx.random.key(91)
        shape = (2, 65, 16, 128)
        q = (mx.random.normal(shape, key=rng) * 0.01).astype(mx.bfloat16)
        k = q * 2
        v = mx.full((2, 65, 32, 128), 0.125, dtype=mx.bfloat16)
        g = mx.broadcast_to(
            mx.where((mx.arange(65)[None, :, None] % 15) == 2, 0.0, 0.95),
            v.shape[:-1],
        )
        h0 = mx.full((2, 32, 128, 128), 0.5, dtype=mx.float32)
        args = (q, k, v, g, mx.full(g.shape, 0.25), h0)
        cotangents = (mx.full_like(v, 0.01), mx.full_like(h0, 0.01))

        def run(chunk, fallback):
            with mx.config.scoped_update(
                MLX_GATED_DELTA_CHUNK=16,
                MLX_GATED_DELTA_STAGED=1,
                MLX_GATED_DELTA_STAGED_CHUNK=chunk,
                MLX_GATED_DELTA_VJP_FALLBACK=fallback,
            ):
                outputs, grads = mx.vjp(
                    lambda *args: mx.fast.gated_delta_update(*args, stream=mx.gpu),
                    args,
                    cotangents,
                )
                mx.eval(outputs, grads)
            return outputs, grads

        for chunk in (16, 32):
            with self.subTest(chunk=chunk):
                expected, grad_ref = run(chunk, 1)
                actual, grads = run(chunk, 0)
                for result, ref in zip(actual, expected):
                    self.assertTrue(mx.array_equal(result, ref).item())
                for index, (result, ref) in enumerate(zip(grads, grad_ref)):
                    with self.subTest(gradient=index):
                        self.assertTrue(mx.all(mx.isfinite(result)).item())
                        self.assertEqualArray(result, ref, atol=2e-3, rtol=2e-2)

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_gated_delta_fallback(self):
        for dims in self.fallback_dims:
            (out, hf), (out_ref, hf_ref) = runner(dims, mx.cpu)
            msg = f"Failed on Dimensions: {dims}"
            self.assertTrue(
                mx.allclose(out_ref, out, atol=1e-4, rtol=1e-4), msg="Out " + msg
            )
            self.assertTrue(
                mx.allclose(hf_ref, hf, atol=1e-4, rtol=1e-4), msg="State " + msg
            )

    def test_gated_delta_fallback_masked(self):
        for dims in self.fallback_dims:
            B, Hk, Hv, T, Dk, Dv = dims

            q = mx.random.normal(shape=(B, T, Hk, Dk))
            k = mx.random.normal(shape=(B, T, Hk, Dk))
            k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
            v = mx.random.normal(shape=(B, T, Hv, Dv))
            g = mx.random.uniform(shape=(B, T, Hv))
            b = mx.sigmoid(mx.random.normal(shape=(B, T, Hv)))
            h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)

            # make a mask
            lengths = mx.random.randint(1, T + 1, shape=(B,))
            mask = mx.arange(T)[None, :] < lengths[:, None]
            # mask one input in python
            mask_float = mask.astype(q.dtype)
            km = k * mask_float[..., None, None]
            vm = v * mask_float[..., None, None]
            qm = q * mask_float[..., None, None]
            bm = b * mask_float[..., None]
            gm = mx.where(mask[..., None], g, 1.0)

            out_ref, hf_ref = mx.fast.gated_delta_update(
                qm,
                km,
                vm,
                gm,
                bm,
                initial_state=h0,
            )

            mx.eval(out_ref, hf_ref)
            out, hf = mx.fast.gated_delta_update(
                q,
                k,
                v,
                g,
                b,
                initial_state=h0,
                mask=mask,
            )
            mx.eval(out, hf)

            msg = f"Failed on Dimensions: {dims}"
            self.assertTrue(
                mx.allclose(out_ref, out, atol=1e-4, rtol=1e-4), msg="Out " + msg
            )
            self.assertTrue(
                mx.allclose(hf_ref, hf, atol=1e-4, rtol=1e-4), msg="State " + msg
            )

    def test_gated_delta_dtypes(self):
        dtypes = [mx.bfloat16, mx.float32]
        for dtype in dtypes:
            for dims in [self.base_dims]:
                B, Hk, Hv, T, Dk, Dv = dims

                q = mx.random.normal(shape=(B, T, Hk, Dk), dtype=dtype)
                k = mx.random.normal(shape=(B, T, Hk, Dk), dtype=dtype)
                k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
                v = mx.random.normal(shape=(B, T, Hv, Dv), dtype=dtype)
                g = mx.random.uniform(shape=(B, T, Hv), dtype=dtype)
                b = mx.sigmoid(mx.random.normal(shape=(B, T, Hv), dtype=dtype))
                h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)

                out, hf = mx.fast.gated_delta_update(q, k, v, g, b, initial_state=h0)

                msg = f"Output dtype mismatch on Dimensions: {dims}"
                self.assertTrue(dtype == out.dtype, msg="Out " + msg)
                self.assertTrue(hf.dtype == mx.float32, msg="State " + msg)

    def test_gated_delta_sequential(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        with mx.config.scoped_update(MLX_GATED_DELTA_CHUNK=0):
            for dims in self.gpu_dims:
                B, Hk, Hv, T, Dk, Dv = dims
                with self.subTest(B=B, Hk=Hk, Hv=Hv, T=T, Dk=Dk, Dv=Dv):
                    (out, hf), (out_ref, hf_ref) = runner(dims, reference=False)
                    self.assertEqualArray(out_ref, out, atol=1e-4, rtol=1e-4)
                    self.assertEqualArray(hf_ref, hf, atol=1e-4, rtol=1e-4)

    def test_gated_delta_vectorized_g(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        for dims in self.gpu_dims:
            (out, hf), (out_ref, hf_ref) = runner(
                dims, reference=has_torch, vectorized_g=True
            )
            mx.eval(out, hf, out_ref, hf_ref)
            self.assertTrue(mx.allclose(out_ref, out, atol=1e-4, rtol=1e-4))
            self.assertTrue(mx.allclose(hf_ref, hf, atol=1e-4, rtol=1e-4))

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_gated_delta_simdgroup(self):
        with mx.config.scoped_update(MLX_GATED_DELTA_CHUNK=8):
            for dims in self.gpu_dims:
                B, Hk, Hv, T, Dk, Dv = dims
                with self.subTest(B=B, Hk=Hk, Hv=Hv, T=T, Dk=Dk, Dv=Dv):
                    (out, hf), (out_ref, hf_ref) = runner(dims, reference=False)
                    self.assertEqualArray(out_ref, out, atol=1e-4, rtol=1e-4)
                    self.assertEqualArray(hf_ref, hf, atol=1e-4, rtol=1e-4)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_gated_delta_nax(self):
        with mx.config.scoped_update(
            MLX_ENABLE_TF32=1,  # make sure nax kernels are tested
            MLX_GATED_DELTA_CHUNK=16,
        ):
            for dims in self.gpu_dims:
                B, Hk, Hv, T, Dk, Dv = dims
                with self.subTest(B=B, Hk=Hk, Hv=Hv, T=T, Dk=Dk, Dv=Dv):
                    (out, hf), (out_ref, hf_ref) = runner(dims, reference=False)
                    self.assertEqualArray(out_ref, out, atol=1e-1, rtol=1e-4)
                    self.assertEqualArray(hf_ref, hf, atol=1e-1, rtol=1e-4)

    @unittest.skipUnless(mx.metal.is_nax_available(), "requires NAX")
    def test_gated_delta_staged_correlated_keys(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")

        def run(args, chunk):
            staged_chunk = (
                {} if chunk is None else {"MLX_GATED_DELTA_STAGED_CHUNK": chunk}
            )
            with mx.config.scoped_update(
                MLX_GATED_DELTA_CHUNK=1 if chunk == 1 else 16,
                MLX_GATED_DELTA_STAGED=1,
                **staged_chunk,
            ):
                result = mx.fast.gated_delta_update(*args)
                mx.eval(*result)
            return result

        for length, pattern in (
            (64, "identical"),
            (2048, "identical"),
            (1041, "alternating"),
            (1024, "correlated"),
        ):
            key_shape = (1, length, 16, 128)
            value_shape = (1, length, 32, 128)
            q = mx.random.normal(key_shape, key=mx.random.key(6399)) / 128
            k = mx.broadcast_to(mx.arange(128) == 0, key_shape)
            v = mx.random.normal(value_shape, key=mx.random.key(1103))
            g = mx.ones(value_shape[:-1])
            state = mx.zeros((1, 32, 128, 128))
            if pattern == "alternating":
                # Reset a nonzero state and use alternating keys in a partial chunk.
                g = mx.where(mx.arange(length)[None, :, None] == 0, 0.0, g)
                k = k * (1 - 2 * (mx.arange(length) % 2))[None, :, None, None]
                state = mx.full(state.shape, 1e4)
            elif pattern == "correlated":
                shared = mx.random.normal((1, 1, 16, 128), key=mx.random.key(128))
                k = shared + 0.02 * mx.random.normal(key_shape, key=mx.random.key(129))
                k = k / mx.linalg.norm(k, axis=-1, keepdims=True)
                g = mx.full(g.shape, 0.9999)
            q, k, v = (x.astype(mx.bfloat16) for x in (q, k, v))
            for beta in (0.9, 1.0):
                args = (q, k, v, g, mx.full(g.shape, beta), state)
                y_ref, state_ref = run(args, 1)
                for chunk in (16, 32, None) if length == 2048 else (16, 32):
                    with self.subTest(
                        length=length, pattern=pattern, beta=beta, chunk=chunk
                    ):
                        y, state_out = run(args, chunk)
                        for actual, expected, atol in (
                            (y, y_ref, 2e-3),
                            (state_out, state_ref, 5e-3),
                        ):
                            actual = actual.astype(mx.float32)
                            expected = expected.astype(mx.float32)
                            self.assertTrue(mx.all(mx.isfinite(actual)).item())
                            error = mx.max(mx.abs(actual - expected)).item()
                            self.assertLessEqual(error, atol)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_gated_delta_vjp(self):
        for dims, vectorized_g in product(self.vjp_dims, (True, False)):
            B, Hk, Hv, T, Dk, Dv = dims

            mx.random.seed(0)
            q = mx.random.normal(shape=(B, T, Hk, Dk))
            k = mx.random.normal(shape=(B, T, Hk, Dk))
            k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
            v = mx.random.normal(shape=(B, T, Hv, Dv))
            g_shape = (B, T, Hv, Dk) if vectorized_g else (B, T, Hv)
            g = mx.sigmoid(mx.random.normal(shape=g_shape))
            b = mx.sigmoid(mx.random.normal(shape=(B, T, Hv)))
            h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)
            primals = [q, k, v, g, b, h0]

            cotans = [
                mx.random.normal(shape=(B, T, Hv, Dv)) * 1e-2,
                mx.random.normal(shape=(B, Hv, Dv, Dk)) * 1e-2,
            ]

            def f(q, k, v, g, b, h0):
                out, state = mx.fast.gated_delta_update(q, k, v, g, b, initial_state=h0)
                return out, state

            def run(fallback, chunk):
                with mx.config.scoped_update(
                    MLX_ENABLE_TF32=1,  # make sure nax kernels are tested
                    MLX_GATED_DELTA_VJP_FALLBACK=1 if fallback else 0,
                    MLX_GATED_DELTA_CHUNK=chunk,
                ):
                    outs, vjps = mx.vjp(f, primals, cotans)
                    mx.eval(outs, vjps)
                return outs, vjps

            o_ref, vjp_ref = run(True, 0)

            for chunk in (0, 16):
                rtol = 1e-5 if chunk == 0 else 1e-2
                atol = 1e-5 if chunk == 0 else 1e-2
                with self.subTest(dims=dims, vectorized_g=vectorized_g, chunk=chunk):
                    o_out, vjp_out = run(False, chunk)
                    for i in range(len(o_ref)):
                        self.assertTrue(
                            mx.allclose(o_ref[i], o_out[i], rtol=rtol, atol=atol),
                            msg=f"Output {i}, dims={dims}, "
                            f"vectorized_g={vectorized_g}, chunk={chunk}",
                        )
                    for i in range(len(vjp_ref)):
                        self.assertTrue(
                            mx.allclose(vjp_ref[i], vjp_out[i], rtol=rtol, atol=atol),
                            msg=f"Grad {i}, dims={dims}, "
                            f"vectorized_g={vectorized_g}, chunk={chunk}",
                        )
            mx.clear_cache()


if __name__ == "__main__":
    mlx_tests.MLXTestRunner(failfast=True)
