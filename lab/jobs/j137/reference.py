"""Values and texts of the original model from `transformers` (fp32, dither off, greedy, one clip at a time)."""
import json
import os
import sys
import wave

import numpy as np
import torch
from safetensors.torch import save_file

import transformers
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
from transformers.models.cohere_asr_v2 import modeling_cohere_asr_v2 as M

MODES = os.environ.get("MODES", "verbatim,clean").split(",")
LANG_OF_PREFIX = {"cmn": "zh"}


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2, (path, w.getframerate(), w.getsampwidth())
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        ch = w.getnchannels()
    return x.reshape(-1, ch).mean(1) if ch > 1 else x


def read_audio(path):
    if path.lower().endswith(".wav"):
        try:
            return read_wav(path)
        except (wave.Error, AssertionError):
            pass
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == 16000, (path, sr)
    return x.mean(1)


class Ref:
    def __init__(self, model_dir, attention="eager"):
        torch.set_grad_enabled(False)
        self.proc = AutoProcessor.from_pretrained(model_dir)
        self.proc.feature_extractor.dither = 0.0
        self.model = CohereAsrV2ForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation=attention
        ).eval()

    def inputs(self, audio, lang, mode):
        prompt = f"<|startofcontext|><|startoftranscript|><|pnc|><|{mode}|><|{lang or 'unklang'}|>"
        return self.proc(audio=audio, text=prompt, sampling_rate=16000, return_tensors="pt")

    def transcribe(self, audio, lang, mode):
        """Every chunk alone (true batch size 1), joined as the processor joins them."""
        inp = self.inputs(audio, lang, mode)
        index = inp["audio_chunk_index"]
        rows, texts, tokens = len(index), [], []
        for r in range(rows):
            n = int(inp["attention_mask"][r].sum())
            out = self.model.generate(
                input_features=inp["input_features"][r : r + 1, : n + 1],
                attention_mask=inp["attention_mask"][r : r + 1, : n + 1],
                decoder_input_ids=inp["decoder_input_ids"][r : r + 1],
                do_sample=False,
                num_beams=1,
            )
            tokens.append(out[0].tolist())
            texts.append(self.proc.tokenizer.decode(out[0], skip_special_tokens=True).strip())
        if rows == 1:
            text = texts[0]
        else:
            parts = [t for t in texts if t]
            unspaced = "".join(parts)
            from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import _is_chinese_or_japanese_script

            cjk = lang in ("ja", "zh") or (lang is None and _is_chinese_or_japanese_script(unspaced))
            text = unspaced if cjk else " ".join(parts)
        return text, tokens


def capture(ref, audio, lang):
    """All golden tensors of one clip. Encoder tensors are trimmed to the valid frames."""
    m = ref.model
    enc, dec = m.model.encoder, m.model.decoder
    head = m.config.encoder_config.hidden_size // m.config.encoder_config.num_attention_heads
    inp = ref.inputs(audio, lang, "verbatim")
    assert len(inp["audio_chunk_index"]) == 1
    feats, mask = inp["input_features"], inp["attention_mask"]
    n = int(mask.sum())
    t1, t2 = (n + 1) // 2, ((n + 1) // 2 + 1) // 2
    t = (t2 + 1) // 2

    got, hooks = {}, []

    def put(name, value):
        if name not in got:
            got[name] = value.detach().float().clone().contiguous()

    def on_out(mod, name, fn=lambda x: x):
        hooks.append(mod.register_forward_hook(lambda _m, _i, o: put(name, fn(o[0] if isinstance(o, tuple) else o))))

    def on_in(mod, name, fn):
        hooks.append(mod.register_forward_pre_hook(lambda _m, i: put(name, fn(i[0]))))

    sub = enc.subsampler
    on_in(sub.layers[2], "sub.stage0", lambda x: x[0, :, :t1])
    on_in(sub.layers[5], "sub.stage1", lambda x: x[0, :, :t2])
    on_in(sub.linear, "sub.flat", lambda x: x[0, :t])
    on_out(sub, "sub.out", lambda x: x[0, :t])

    seq = lambda x: x[0, :t]
    cf = lambda x: x[0, :, :t].T
    l0 = enc.layers[0]
    on_out(l0.norm_feed_forward1, "enc.0.ff1_norm", seq)
    on_out(l0.feed_forward1.gate_proj, "enc.0.ff1_gate", seq)
    on_out(l0.feed_forward1.up_proj, "enc.0.ff1_up", seq)
    on_out(l0.feed_forward1, "enc.0.ff1_out", seq)
    on_in(l0.norm_self_att, "enc.0.after_ff1", seq)
    on_out(l0.norm_self_att, "enc.0.attn_norm", seq)
    a = l0.self_attn
    on_out(a.q_norm, "enc.0.q", seq)  # after q norm, before RoPE
    on_out(a.k_norm, "enc.0.k", seq)
    on_out(a.v_proj, "enc.0.v", lambda x: x[0, :t].reshape(t, -1, head))
    hooks.append(a.register_forward_hook(lambda _m, _i, o: put("enc.0.attn_weights", o[1][0, :, :t, :t])))
    on_in(a.o_proj, "enc.0.attn_ctx", seq)
    on_out(a.o_proj, "enc.0.attn_out", seq)
    on_in(l0.norm_conv, "enc.0.after_attn", seq)
    on_out(l0.norm_conv, "enc.0.conv_norm", seq)
    c = l0.conv
    on_out(c.pointwise_conv1, "enc.0.conv_pw1", cf)
    on_in(c.depthwise_conv, "enc.0.conv_glu", cf)
    on_out(c.depthwise_conv, "enc.0.conv_dw", cf)
    on_out(c.norm, "enc.0.conv_bn", cf)
    on_in(c.pointwise_conv2, "enc.0.conv_silu", cf)
    on_out(c, "enc.0.conv_out", seq)
    on_in(l0.norm_feed_forward2, "enc.0.after_conv", seq)
    on_out(l0.norm_feed_forward2, "enc.0.ff2_norm", seq)
    on_out(l0.feed_forward2, "enc.0.ff2_out", seq)
    for i in range(len(enc.layers)):
        on_out(enc.layers[i], f"enc.{i}.out", seq)

    orig_rope = M.apply_rotary_pos_emb

    def rope(q, k, cos, sin, *a_, **kw):
        q2, k2 = orig_rope(q, k, cos, sin, *a_, **kw)
        if q.shape[-1] == head:
            put("enc.0.q_rope", q2[0, :, :t].transpose(0, 1))
            put("enc.0.k_rope", k2[0, :, :t].transpose(0, 1))
        return q2, k2

    M.apply_rotary_pos_emb = rope
    eo = enc(feats, attention_mask=mask)
    M.apply_rotary_pos_emb = orig_rope
    for h in hooks:
        h.remove()
    hooks.clear()

    out = {"audio": torch.from_numpy(audio.copy()), "mel": feats[0, :n].clone().contiguous()}
    out.update(got)
    out["enc.final"] = eo.last_hidden_state[0, :t].clone().contiguous()
    mem = m.model.multi_modal_projector(eo.last_hidden_state)
    out["bridge"] = mem[0, :t].clone().contiguous()

    text, tokens = ref.transcribe(audio, lang, "verbatim")
    tokens = tokens[0]

    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    cache = EncoderDecoderCache(DynamicCache(config=m.config.decoder_config), DynamicCache(config=m.config.decoder_config))
    ids = inp["decoder_input_ids"]
    for step in range(5):
        got.clear()
        p = f"dec.step{step}"
        all_ = lambda x: x[0]
        on_out(dec.embed_tokens, f"{p}.embed", all_)
        for li, layer in enumerate(dec.layers):
            if step == 0 and li == 0:
                on_out(layer.input_layernorm, f"{p}.layer0.self_norm", all_)
                on_out(layer.self_attn.q_norm, f"{p}.layer0.self_q", all_)
                on_out(layer.self_attn.k_norm, f"{p}.layer0.self_k", all_)
                on_out(layer.self_attn, f"{p}.layer0.self_out", all_)
                on_out(layer.post_attention_layernorm, f"{p}.layer0.cross_norm", all_)
                on_out(layer.encoder_attn.q_norm, f"{p}.layer0.cross_q", all_)
                on_out(layer.encoder_attn.k_norm, f"{p}.layer0.cross_k", lambda x: x[0, :t])
                on_out(layer.encoder_attn, f"{p}.layer0.cross_out", all_)
                on_out(layer.final_layernorm, f"{p}.layer0.ffn_norm", all_)
                on_out(layer.mlp, f"{p}.layer0.ffn_out", all_)
            on_out(layer, f"{p}.layer{li}.out", all_)
        on_out(dec.norm, f"{p}.norm", all_)
        inp_ids = ids if step == 0 else ids[:, -1:]
        o = dec(
            input_ids=inp_ids,
            encoder_hidden_states=mem,
            encoder_attention_mask=eo.attention_mask,
            cache=cache,
            use_cache=True,
        )
        logits = m.proj_out(o.last_hidden_state)
        out.update(got)
        out[f"{p}.logits"] = logits[0].clone().contiguous()
        for h in hooks:
            h.remove()
        hooks.clear()
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        if ids.shape[1] < len(tokens):
            assert int(nxt) == tokens[ids.shape[1]], (step, int(nxt), tokens[ids.shape[1]])
        ids = torch.cat([ids, nxt], 1)
        if int(nxt) == 3:
            break

    out["tokens"] = torch.tensor(tokens, dtype=torch.float32)
    return {k: v.contiguous() for k, v in out.items()}, text, tokens


def lang_of(name):
    p = name.split("_")[0].split("-")[0]
    return LANG_OF_PREFIX.get(p, p)


def run_texts(ref, items, out_path):
    """One JSON line per clip and mode. Resumes: lines already written are skipped."""
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {(j["id"], j["mode"]) for j in map(json.loads, f)}
    with open(out_path, "a") as f:
        for i, it in enumerate(items):
            audio = read_audio(it["path"])
            for mode in MODES:
                if (it["id"], mode) in done:
                    continue
                text, tokens = ref.transcribe(audio, it["language"], mode)
                row = {
                    "id": it["id"],
                    "language": it["language"],
                    "mode": mode,
                    "seconds": round(len(audio) / 16000, 3),
                    "text": text,
                    "tokens": tokens,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            print(i + 1, "/", len(items), it["id"], flush=True)


def main():
    """MODEL OUT_FOLDER CLIP.wav LANGUAGE [MOST_TOKENS]: every value of one clip.  MODEL --texts IN.jsonl OUT.jsonl: only texts."""
    ref = Ref(sys.argv[1], "sdpa" if sys.argv[2] == "--texts" else "eager")
    if sys.argv[2] == "--texts":
        with open(sys.argv[3]) as f:
            return run_texts(ref, [json.loads(line) for line in f if line.strip()], sys.argv[4])
    out, clip, lang = sys.argv[2:5]
    tensors, text, tokens = capture(ref, read_wav(clip), lang)
    save_file(tensors, f"{out}/reference.safetensors", metadata={"order": json.dumps(list(tensors))})
    with open(f"{out}/reference.json", "w") as f:
        json.dump(tokens, f)
    print(len(tensors), "tensors,", len(tokens), "tokens")


if __name__ == "__main__":
    main()
