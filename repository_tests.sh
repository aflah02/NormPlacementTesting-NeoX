#!/usr/bin/env bash
# The repository tests create configs, checkpoints and logs in their checkout.
set -euo pipefail
work=$(mktemp -d)
git archive HEAD | tar -xf - -C "$work"
cd "$work"
mkdir -p data
cp /test-data/gpt2-{vocab.json,merges.txt} data/
export PYTHONPATH="$work:/checkout/logs/weight_decay_exclude_testing/moe_packages:/test-plugins"
if [[ $1 == cpu-all ]]; then
    # These tests ask Hugging Face for "gpt2" and tiktoken for "cl100k_base".
    mkdir gpt2
    cp data/gpt2-vocab.json gpt2/vocab.json
    cp data/gpt2-merges.txt gpt2/merges.txt
    cp tests/data/hf_cache/tokenizer/gpt2.json gpt2/tokenizer.json
    export TIKTOKEN_CACHE_DIR=/test-data/tiktoken
    exec python -m pytest -c tests/pytest.ini -p no:cacheprovider -q -ra -m cpu tests
fi
mkdir -p data/enwik8
cp /test-data/enwik8/enwik8_text_document.{bin,idx} data/enwik8/
python -m pytest -c tests/pytest.ini -p no:cacheprovider -q --forked tests/unit/test_convert_neox_to_hf_pipeline.py
exec python -m pytest -c tests/pytest.ini -p no:cacheprovider -q -ra --forked -m 'not cpu' tests
