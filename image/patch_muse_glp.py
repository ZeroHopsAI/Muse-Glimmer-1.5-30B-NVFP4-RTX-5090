"""Patch MuseGlimmerModel, GPUModelRunner, and InputProcessor for optional GLP steering.

When VLLM_MUSE_GLP_PATH is unset (default), MuseGlimmerModel allocates no
steering buffers, executes zero extra ops in forward(), and leaves KV prefix
cache salts unchanged (failing closed only if a request asks for non-zero
glp_alpha/steering_scale).

When VLLM_MUSE_GLP_PATH is set:
1. MuseGlimmerModel validates the GGUF vector, registers non-persistent FP32
   buffers (_glp_steer, _glp_dir_scales, and per-token _glp_token_alpha), and
   applies the symmetric post-layer projection right before
   _maybe_add_hidden_state().
2. GPUModelRunner tracks each active request's effective alpha (from
   vllm_xargs.glp_alpha / steering_scale, falling back to the server default)
   and populates _glp_token_alpha in place before every forward pass / CUDA
   graph replay so unsteered and steered requests can share one server and even
   run in the same batch.
3. InputProcessor mixes the request's effective alpha into cache_salt so KV
   prefix cache blocks never mix across different steering strengths.
"""
from pathlib import Path

import vllm

MARKER = "# [muse-glp] optional post-layer residual projection"

root = Path(vllm.__file__).resolve().parent

# 1. Patch vllm/model_executor/models/muse_glimmer.py
mg_path = root / "model_executor/models/muse_glimmer.py"
src = mg_path.read_text()

if MARKER not in src:
    old_init = """        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )"""

    new_init = f"""        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        {MARKER}
        self._glp_active = False
        self._glp_default_alpha = 0.0
        from vllm.model_executor.models.muse_glp import load_glp_from_env

        _glp_spec = load_glp_from_env(
            num_layers=int(config.num_hidden_layers),
            hidden_size=int(config.hidden_size),
        )
        if _glp_spec is not None:
            _glp_dev = self.norm.weight.device
            _glp_max_tokens = max(
                int(vllm_config.scheduler_config.max_num_batched_tokens), 512
            )
            self.register_buffer(
                "_glp_steer",
                _glp_spec.stack.to(device=_glp_dev),
                persistent=False,
            )
            self.register_buffer(
                "_glp_dir_scales",
                _glp_spec.dir_scales.to(device=_glp_dev),
                persistent=False,
            )
            self.register_buffer(
                "_glp_token_alpha",
                torch.full(
                    (_glp_max_tokens,),
                    _glp_spec.alpha,
                    dtype=torch.float32,
                    device=_glp_dev,
                ),
                persistent=False,
            )
            self._glp_default_alpha = _glp_spec.alpha
            self._glp_active = True"""

    assert src.count(old_init) == 1, f"anchor old_init count={src.count(old_init)}"
    src = src.replace(old_init, new_init, 1)

    old_loop = """        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(positions, hidden_states, residual)
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, None
            )"""

    new_loop = """        _glp_alpha = (
            self._glp_token_alpha[: hidden_states.shape[0]].unsqueeze(-1)
            if self._glp_active
            else None
        )
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(positions, hidden_states, residual)
            if self._glp_active:
                _glp_dirs = self._glp_steer[layer_idx]
                _glp_h = hidden_states.float()
                _glp_coeff = torch.matmul(_glp_h, _glp_dirs.transpose(0, 1))
                _glp_proj = torch.matmul(
                    (_glp_coeff * self._glp_dir_scales) * _glp_alpha, _glp_dirs
                )
                hidden_states = (_glp_h - _glp_proj).to(hidden_states.dtype)
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, None
            )"""

    assert src.count(old_loop) == 1, f"anchor old_loop count={src.count(old_loop)}"
    src = src.replace(old_loop, new_loop, 1)
    mg_path.write_text(src)
    print(f"Patched {mg_path}")

# 2. Patch vllm/v1/worker/gpu/model_runner.py
mr_path = root / "v1/worker/gpu/model_runner.py"
mr = mr_path.read_text()

if MARKER not in mr:
    old_remove = """        self.lora_state.remove_request(req_id)
        return True"""
    new_remove = f"""        self.lora_state.remove_request(req_id)
        {MARKER}
        if hasattr(self, "_muse_glp_req_alpha"):
            self._muse_glp_req_alpha.pop(req_id, None)
        return True"""
    assert mr.count(old_remove) == 1, f"anchor old_remove count={mr.count(old_remove)}"
    mr = mr.replace(old_remove, new_remove, 1)

    old_add = """            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)"""
    new_add = """            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)
            _glp_inner = getattr(self.model, "model", None)
            if getattr(_glp_inner, "_glp_active", False):
                from vllm.model_executor.models.muse_glp import extract_request_alpha

                if not hasattr(self, "_muse_glp_req_alpha"):
                    self._muse_glp_req_alpha = {}
                _sp = new_req_data.sampling_params
                _alpha, _ = extract_request_alpha(
                    _sp.extra_args if _sp is not None else None,
                    _glp_inner._glp_default_alpha,
                )
                self._muse_glp_req_alpha[req_id] = _alpha"""
    assert mr.count(old_add) == 1, f"anchor old_add count={mr.count(old_add)}"
    mr = mr.replace(old_add, new_add, 1)

    old_run = """        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:"""
    new_run = """        _glp_inner = getattr(self.model, "model", None)
        if getattr(_glp_inner, "_glp_active", False):
            from vllm.model_executor.models.muse_glp import fill_token_alpha_buffer

            fill_token_alpha_buffer(
                _glp_inner._glp_token_alpha,
                input_batch.req_ids,
                input_batch.query_start_loc_np,
                input_batch.num_tokens_after_padding,
                getattr(self, "_muse_glp_req_alpha", {}),
                _glp_inner._glp_default_alpha,
            )

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:"""
    assert mr.count(old_run) == 1, f"anchor old_run count={mr.count(old_run)}"
    mr = mr.replace(old_run, new_run, 1)
    mr_path.write_text(mr)
    print(f"Patched {mr_path}")

# 3. Patch vllm/v1/engine/input_processor.py
ip_path = root / "v1/engine/input_processor.py"
ip = ip_path.read_text()

if MARKER not in ip:
    old_salt = """            cache_salt=decoder_input.get("cache_salt"),"""
    new_salt = f"""            {MARKER}
            cache_salt=__import__(
                "vllm.model_executor.models.muse_glp",
                fromlist=["salt_cache_for_glp"],
            ).salt_cache_for_glp(
                decoder_input.get("cache_salt"),
                sampling_params.extra_args if sampling_params is not None else None,
            ),"""
    assert ip.count(old_salt) == 1, f"anchor old_salt count={ip.count(old_salt)}"
    ip = ip.replace(old_salt, new_salt, 1)
    ip_path.write_text(ip)
    print(f"Patched {ip_path}")
