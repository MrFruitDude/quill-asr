# To be read by other scripts: gets the published 2B model (Apache 2.0) into ./large and checks it.
repo=https://huggingface.co/CohereLabs/cohere-transcribe-2.0/resolve/main
mkdir -p large/tests
for f in config.json generation_config.json processor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json \
  chat_template.jinja tests/samples.json; do
  curl -sL --fail --retry 5 -o "large/$f" "$repo/$f" || echo "no $f"
done
curl -sL --fail --retry 5 --retry-all-errors -o large/model.safetensors "$repo/model.safetensors" || exit 2
echo "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30  large/model.safetensors" | { sha256sum -c 2>/dev/null || shasum -a 256 -c; } || exit 2
echo "the 2B model is here after $SECONDS s; $(df -h . | tail -1)"
