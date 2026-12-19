"""Let HfRenderer reuse token IDs for the unchanged head of a chat prompt.

Tokenizing a long rendered prompt costs about 1.5 ms per thousand tokens on
every request, including warm follow-ups whose KV cache is already resident.
With VLLM_MUSE_PROMPT_TOKEN_CACHE=1 the renderer encodes long prompts in
independent pieces, keeps the last few prompts and reuses the pieces a new
prompt shares with one of them. Requests
that ask for offsets, truncation, padding or detokenization, or that carry
media or prompt embeddings, take the stock path.
"""
from pathlib import Path

import vllm

path = Path(vllm.__file__).resolve().parent / "renderers/hf.py"
text = path.read_text()

old_import = "from .base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS, BaseRenderer\n"
new_import = old_import + "from .muse_token_cache import PromptTokenCache, analyze\n"

old_init = """        self._apply_chat_template_async = make_async(
            safe_apply_chat_template, executor=self._executor
        )

    def _prepare_tokenizer(self, tokenizer: HfTokenizer) -> None:"""
new_init = """        self._apply_chat_template_async = make_async(
            safe_apply_chat_template, executor=self._executor
        )
        self._muse_token_cache: PromptTokenCache | None | bool = (
            type(self) is HfRenderer
            and os.environ.get("VLLM_MUSE_PROMPT_TOKEN_CACHE") == "1"
            and not getattr(self.model_config, "enable_prompt_embeds", False)
        )

    def _tokenize_prompt(self, prompt, params):
        cache = self._muse_token_cache
        if cache is True:
            rules = analyze(self.get_tokenizer())
            cache = PromptTokenCache(rules) if rules else None
            self._muse_token_cache = cache
        if (
            cache
            and type(prompt) is dict
            and prompt.keys() == {"prompt"}
            and type(prompt["prompt"]) is str
            and params.pad_prompt_tokens is None
            and params.truncate_prompt_tokens is None
            and params.truncation_side is None
            and not params.do_lower_case
            and not params.return_token_offsets
            and not params.retain_token_offsets
            and not params.needs_detokenization
        ):
            ids = cache.encode(
                self.get_tokenizer(), prompt["prompt"], params.get_encode_kwargs()
            )
            return self._build_tokens_prompt(ids, prompt)
        return super()._tokenize_prompt(prompt, params)

    def _prepare_tokenizer(self, tokenizer: HfTokenizer) -> None:"""

for old, new in ((old_import, new_import), (old_init, new_init)):
    assert text.count(old) == 1, f"Expected 1 anchor in {path}: {old[:50]!r}"
    text = text.replace(old, new, 1)
if "\nimport os\n" not in text:
    text = text.replace("\nimport ", "\nimport os\nimport ", 1)
path.write_text(text)
print(f"Patched {path}")
