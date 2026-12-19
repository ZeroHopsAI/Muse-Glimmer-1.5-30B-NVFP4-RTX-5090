#!/usr/bin/env bash
# Digests come from LFS metadata or bytes matched to the Git blob IDs
# published at the two revisions in config.sh.
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

verify_checkpoint() (
  local directory="$1" revision="$2" expected="$3"
  cd "$directory"
  if [[ ! -f .installed-revision || "$(cat .installed-revision)" != "$revision" ]]; then
    echo "$directory: expected revision $revision" >&2
    exit 1
  fi
  shopt -s nullglob
  local shards=(*.safetensors)
  if (( ${#shards[@]} != expected )); then
    echo "$directory: expected $expected safetensors files, found ${#shards[@]}" >&2
    exit 1
  fi
  echo "Verifying $directory"
  sha256sum --check --strict
  if command -v filefrag >/dev/null; then
    filefrag "${shards[@]}" || echo "Extent counts unavailable for $directory" >&2
  fi
)

verify_checkpoint "$MODEL_DIR" "$MODEL_REVISION" 5 <<'TARGET'
577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc  model-00001-of-00005.safetensors
902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d  model-00002-of-00005.safetensors
e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd  model-00003-of-00005.safetensors
8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b  model-00004-of-00005.safetensors
331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b  model-00005-of-00005.safetensors
ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3  chat_template.jinja
9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e  config.json
2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9  generation_config.json
40ee23b2b9371dd31100261f0e070316a8b95f3e7675224fc7716bebe1fc87d8  hf_quant_config.json
a2fa2095e1b2ee844f0f03075c9672191a03893433689fe7b1b77197707e309a  model.safetensors.index.json
784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8  processor_config.json
aac15dad631f6ffce224498f9621789baa22209c10be31049cac835bb39d32bf  qat_quantization_spec.json
c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d  tokenizer.json
69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f  tokenizer_config.json
TARGET
verify_checkpoint "$DRAFT_DIR" "$DRAFT_REVISION" 1 <<'DRAFT'
afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe  model.safetensors
f9fc7c8777e92da5c9802b34b0940f57500080cb78f413ac59a867b2c6e45b53  config.json
fcb7a7553b54ad019a26b22b97ec0adac44c7144d0504f1f1ff124e17acfb397  hf_quant_config.json
0d7703c703be551e4c570f26189fc97e44ab3d14f13a5d4ec10f80feb0c37bc2  model.safetensors.index.json
DRAFT
