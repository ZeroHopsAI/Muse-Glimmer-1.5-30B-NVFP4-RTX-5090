"""Patch MuseGlimmerAttention, MuseGlimmerDecoderLayer, MuseGlimmerModel,
GPUModelRunner, and InputProcessor for optional inline Thinkingless rank-1 edits.

When VLLM_MUSE_THINKINGLESS_PATH is unset (default), MuseGlimmerModel allocates
no Thinkingless buffers, executes zero extra ops in forward(), and leaves KV
prefix cache salts unchanged (failing closed only if a request asks for a
non-zero thinkingless_scale).

When VLLM_MUSE_THINKINGLESS_PATH is set:
1. MuseGlimmerModel validates the rank-1 safetensors adapter, registers
   non-persistent FP32 buffers on only the edited attention layers (10 o_proj
   sites + 1 gate_proj site for Thinkingless) plus a shared per-token scale
   buffer (_tl_token_scale), keeping packed QKVG and all SM120 fusions intact
   without enabling vLLM's LoRA runtime.
2. GPUModelRunner tracks each active request's effective thinkingless_scale
   (from vllm_xargs.thinkingless_scale, falling back to the server default)
   and populates _tl_token_scale in place before every forward pass / CUDA
   graph replay.
3. InputProcessor mixes the request's effective thinkingless_scale into
   cache_salt so KV prefix cache blocks never mix across different scales.
"""
from pathlib import Path

import vllm

MARKER = "# [muse-thinkingless] optional inline rank-1 attention edits"

root = Path(vllm.__file__).resolve().parent


def replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    assert count == 1, f"Expected 1 anchor for {label}, found {count}"
    return src.replace(old, new, 1)


# 1. Patch vllm/models/muse_glimmer/common/model.py
mg_path = root / "models/muse_glimmer/common/model.py"
src = mg_path.read_text()

if MARKER not in src:
    # 1a. MuseGlimmerAttention.__init__ and forward
    src = replace_once(
        src,
        """        self._fuse_swa_qknorm_rope_kv = (""",
        f"""        {MARKER}
        self.register_buffer("_tl_o_a", None, persistent=False)
        self.register_buffer("_tl_o_b", None, persistent=False)
        self.register_buffer("_tl_gate_a", None, persistent=False)
        self.register_buffer("_tl_gate_b", None, persistent=False)
        self._fuse_swa_qknorm_rope_kv = (""",
        "attention init",
    )

    src = replace_once(
        src,
        """    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:""",
        """    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        tl_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:""",
        "attention forward signature",
    )

    src = replace_once(
        src,
        """        if gate is None:
            assert self.output_gate_proj is not None
            gate, _ = self.output_gate_proj(hidden_states)
            attn_output = torch.sigmoid(gate) * attn_output
        else:
            attn_output = apply_packed_gate(attn_output, gate)

        del packed_qkv, qkv, gate
        output, _ = self.o_proj(attn_output)
        return output""",
        """        _tl_ga = getattr(self, "_tl_gate_a", None)
        if gate is None:
            assert self.output_gate_proj is not None
            gate, _ = self.output_gate_proj(hidden_states)
            if _tl_ga is not None and tl_scale is not None:
                gate = torch.ops.vllm.muse_rank1_add(
                    gate, hidden_states, _tl_ga, self._tl_gate_b, tl_scale
                )
            attn_output = torch.sigmoid(gate) * attn_output
        else:
            if _tl_ga is not None and tl_scale is not None:
                gate = torch.ops.vllm.muse_rank1_add(
                    gate, hidden_states, _tl_ga, self._tl_gate_b, tl_scale
                )
            attn_output = apply_packed_gate(attn_output, gate)

        del packed_qkv, qkv, gate
        output, _ = self.o_proj(attn_output)
        _tl_oa = getattr(self, "_tl_o_a", None)
        if _tl_oa is not None and tl_scale is not None:
            output = torch.ops.vllm.muse_rank1_add(
                output, attn_output, _tl_oa, self._tl_o_b, tl_scale
            )
        return output""",
        "attention forward hooks",
    )

    # 1b. MuseGlimmerDecoderLayer.forward
    src = replace_once(
        src,
        """        glp: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:""",
        """        glp: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        tl_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:""",
        "decoder layer signature",
    )

    src = replace_once(
        src,
        """        x = self.self_attn(positions=positions, hidden_states=normalized_input)
        del normalized_input""",
        """        if tl_scale is not None:
            x = self.self_attn(
                positions=positions,
                hidden_states=normalized_input,
                tl_scale=tl_scale,
            )
        else:
            x = self.self_attn(positions=positions, hidden_states=normalized_input)
        del normalized_input""",
        "decoder layer self_attn call",
    )

    # 1c. MuseGlimmerModel.__init__ and forward
    src = replace_once(
        src,
        """            self._glp_default_alpha = _glp_spec.alpha
            self._glp_active = True""",
        """            self._glp_default_alpha = _glp_spec.alpha
            self._glp_active = True

        self._tl_active = False
        self._tl_default_scale = 0.0
        from vllm.models.muse_glimmer.common.muse_thinkingless import (
            load_thinkingless_from_env,
        )

        _tl_q_size = int(config.num_attention_heads) * int(config.head_dim)
        _tl_spec = load_thinkingless_from_env(
            num_layers=int(config.num_hidden_layers),
            hidden_size=int(config.hidden_size),
            q_size=_tl_q_size,
        )
        if _tl_spec is not None:
            _tl_dev = self.norm.weight.device
            _tl_max_tokens = max(
                int(vllm_config.scheduler_config.max_num_batched_tokens), 512
            )
            self.register_buffer(
                "_tl_token_scale",
                torch.full(
                    (_tl_max_tokens,),
                    _tl_spec.scale,
                    dtype=torch.float32,
                    device=_tl_dev,
                ),
                persistent=False,
            )
            for _layer_idx, (_a, _b) in _tl_spec.o_proj.items():
                if self.start_layer <= _layer_idx < self.end_layer:
                    _attn = self.layers[_layer_idx].self_attn
                    _attn.register_buffer("_tl_o_a", _a.to(device=_tl_dev), persistent=False)
                    _attn.register_buffer("_tl_o_b", _b.to(device=_tl_dev), persistent=False)
            for _layer_idx, (_a, _b) in _tl_spec.gate_proj.items():
                if self.start_layer <= _layer_idx < self.end_layer:
                    _attn = self.layers[_layer_idx].self_attn
                    _attn.register_buffer("_tl_gate_a", _a.to(device=_tl_dev), persistent=False)
                    _attn.register_buffer("_tl_gate_b", _b.to(device=_tl_dev), persistent=False)
            self._tl_default_scale = _tl_spec.scale
            self._tl_active = True""",
        "model init",
    )

    src = replace_once(
        src,
        """        glp_alpha = (
            self._glp_token_alpha[: hidden_states.shape[0]]
            if self._glp_active
            else None
        )""",
        """        glp_alpha = (
            self._glp_token_alpha[: hidden_states.shape[0]]
            if self._glp_active
            else None
        )
        tl_scale = (
            self._tl_token_scale[: hidden_states.shape[0]]
            if getattr(self, "_tl_active", False)
            else None
        )""",
        "model forward tl_scale",
    )

    src = replace_once(
        src,
        """                glp=(
                    (self._glp_steer[layer_idx], self._glp_dir_scales[layer_idx], glp_alpha)
                    if glp_alpha is not None
                    else None
                ),
            )""",
        """                glp=(
                    (self._glp_steer[layer_idx], self._glp_dir_scales[layer_idx], glp_alpha)
                    if glp_alpha is not None
                    else None
                ),
                tl_scale=tl_scale,
            )""",
        "model forward layer call",
    )

    mg_path.write_text(src)
    print(f"Patched {mg_path}")

# 2. Patch vllm/v1/worker/gpu/model_runner.py
mr_path = root / "v1/worker/gpu/model_runner.py"
mr = mr_path.read_text()

if MARKER not in mr:
    mr = replace_once(
        mr,
        """        if hasattr(self, "_muse_glp_req_alpha"):
            self._muse_glp_req_alpha.pop(req_id, None)
        return True""",
        f"""        if hasattr(self, "_muse_glp_req_alpha"):
            self._muse_glp_req_alpha.pop(req_id, None)
        {MARKER}
        if hasattr(self, "_muse_tl_req_scale"):
            self._muse_tl_req_scale.pop(req_id, None)
        return True""",
        "model_runner remove_request",
    )

    mr = replace_once(
        mr,
        """                self._muse_glp_req_alpha[req_id] = _alpha""",
        """                self._muse_glp_req_alpha[req_id] = _alpha
            if getattr(_glp_inner, "_tl_active", False):
                from vllm.models.muse_glimmer.common.muse_thinkingless import (
                    extract_request_scale,
                )

                if not hasattr(self, "_muse_tl_req_scale"):
                    self._muse_tl_req_scale = {}
                _sp = new_req_data.sampling_params
                _scale, _ = extract_request_scale(
                    _sp.extra_args if _sp is not None else None,
                    _glp_inner._tl_default_scale,
                )
                self._muse_tl_req_scale[req_id] = _scale""",
        "model_runner add_request",
    )

    mr = replace_once(
        mr,
        """        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:""",
        """        if getattr(_glp_inner, "_tl_active", False):
            from vllm.models.muse_glimmer.common.muse_thinkingless import (
                fill_token_scale_buffer,
            )

            fill_token_scale_buffer(
                _glp_inner._tl_token_scale,
                input_batch.req_ids,
                input_batch.query_start_loc_np,
                input_batch.num_tokens_after_padding,
                getattr(self, "_muse_tl_req_scale", {}),
                _glp_inner._tl_default_scale,
            )

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:""",
        "model_runner execute",
    )
    mr_path.write_text(mr)
    print(f"Patched {mr_path}")

# 3. Patch vllm/v1/engine/input_processor.py
ip_path = root / "v1/engine/input_processor.py"
ip = ip_path.read_text()

if MARKER not in ip:
    ip = replace_once(
        ip,
        """            cache_salt=__import__(
                "vllm.models.muse_glimmer.common.muse_glp",
                fromlist=["salt_cache_for_glp"],
            ).salt_cache_for_glp(
                decoder_input.get("cache_salt"),
                sampling_params.extra_args if sampling_params is not None else None,
            ),""",
        f"""            {MARKER}
            cache_salt=__import__(
                "vllm.models.muse_glimmer.common.muse_thinkingless",
                fromlist=["salt_cache_for_thinkingless"],
            ).salt_cache_for_thinkingless(
                __import__(
                    "vllm.models.muse_glimmer.common.muse_glp",
                    fromlist=["salt_cache_for_glp"],
                ).salt_cache_for_glp(
                    decoder_input.get("cache_salt"),
                    sampling_params.extra_args if sampling_params is not None else None,
                ),
                sampling_params.extra_args if sampling_params is not None else None,
                prompt_token_ids=prompt_token_ids,
                tokenizer=self.tokenizer,
                sampling_params=sampling_params,
            ),""",
        "input_processor cache_salt",
    )
    ip_path.write_text(ip)
    print(f"Patched {ip_path}")

# 4. Patch vllm/v1/request.py so RustFrontend requests (which bypass Python
# InputProcessor) also get effort-gated and cache-salted before KV block hashing.
req_path = root / "v1/request.py"
req = req_path.read_text()

if MARKER not in req:
    req = replace_once(
        req,
        """        return cls(
            request_id=request.request_id,""",
        f"""        {MARKER}
        _tl_cache_salt = __import__(
            "vllm.models.muse_glimmer.common.muse_thinkingless",
            fromlist=["salt_cache_for_thinkingless"],
        ).salt_cache_for_thinkingless(
            request.cache_salt,
            request.sampling_params.extra_args
            if request.sampling_params is not None
            else None,
            prompt_token_ids=request.prompt_token_ids,
            sampling_params=request.sampling_params,
        )
        if _tl_cache_salt != request.cache_salt:
            block_hashes = None
        return cls(
            request_id=request.request_id,""",
        "request from_engine_core_request setup",
    )
    req = replace_once(
        req,
        """            lora_request=request.lora_request,
            cache_salt=request.cache_salt,""",
        """            lora_request=request.lora_request,
            cache_salt=_tl_cache_salt,""",
        "request from_engine_core_request cache_salt",
    )
    req_path.write_text(req)
    print(f"Patched {req_path}")
