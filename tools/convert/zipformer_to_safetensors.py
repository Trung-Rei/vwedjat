# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "safetensors", "sentencepiece", "numpy"]
# ///
"""Convert an icefall Zipformer transducer, streaming or offline, to a vwedjat model folder.

    uv run tools/convert/zipformer_to_safetensors.py \
        --checkpoint pretrained.pt --bpe-model bpe.model --out models/zipformer-streaming-en

writes

    config.json        architecture, fbank and streaming settings, tokens
    model.safetensors  the inference weights (float32), named as in icefall
    bpe.model          the SentencePiece model, unchanged
    README.md          model card: source and license

The architecture values are icefall's zipformer/train.py defaults, which the
reference checkpoints use: Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17
(trained with --causal 1, the default here) and, with --causal 0,
Zengwei/icefall-asr-librispeech-zipformer-2023-05-15. Pass --encoder-* to convert one
trained with others.
"""

import argparse
import hashlib
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file
import sentencepiece as spm

# used to train the transducer, not to run it
TRAINING_ONLY = ("simple_am_proj.", "simple_lm_proj.")


def ints(text):
    return [int(v) for v in text.split(",")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="icefall pretrained.pt ({'model': state_dict})")
    p.add_argument("--bpe-model", required=True, help="data/lang_bpe_500/bpe.model")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--source", default="Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17",
                   help="where the checkpoint comes from, for config.json and the model card")
    # icefall zipformer/train.py defaults
    p.add_argument("--num-encoder-layers", default="2,2,3,4,3,2")
    p.add_argument("--downsampling-factor", default="1,2,4,8,4,2")
    p.add_argument("--feedforward-dim", default="512,768,1024,1536,1024,768")
    p.add_argument("--num-heads", default="4,4,4,8,4,4")
    p.add_argument("--encoder-dim", default="192,256,384,512,384,256")
    p.add_argument("--encoder-unmasked-dim", default="192,192,256,256,256,192")
    p.add_argument("--cnn-module-kernel", default="31,31,15,15,15,31")
    p.add_argument("--query-head-dim", type=int, default=32)
    p.add_argument("--value-head-dim", type=int, default=12)
    p.add_argument("--pos-head-dim", type=int, default=4)
    p.add_argument("--pos-dim", type=int, default=48)
    p.add_argument("--decoder-dim", type=int, default=512)
    p.add_argument("--joiner-dim", type=int, default=512)
    p.add_argument("--context-size", type=int, default=2)
    p.add_argument("--causal", type=int, choices=[0, 1], default=1, help="1: streaming (causal) model, 0: offline")
    # streaming settings of the release (its export.sh)
    p.add_argument("--chunk-size", type=int, default=16, help="encoder frames per chunk, after the x2 embed")
    p.add_argument("--left-context-frames", type=int, default=128)
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    weights = {k: v.detach().to(torch.float32).contiguous() for k, v in state.items() if not k.startswith(TRAINING_ONLY)}
    dropped = sorted(k for k in state if k.startswith(TRAINING_ONLY))

    sp = spm.SentencePieceProcessor(model_file=args.bpe_model)
    tokens = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]

    vocab_size, decoder_dim = weights["decoder.embedding.weight"].shape
    if vocab_size != len(tokens):
        raise SystemExit(f"decoder.embedding has {vocab_size} rows, bpe.model has {len(tokens)} pieces")
    if decoder_dim != args.decoder_dim:
        raise SystemExit(f"decoder.embedding is {decoder_dim} wide, --decoder-dim is {args.decoder_dim}")
    if tokens[0] != "<blk>":
        raise SystemExit(f"token 0 is {tokens[0]!r}, expected <blk> (blank)")

    config = {
        "architecture": "zipformer2-transducer",
        "source": {
            "repo": args.source,
            "checkpoint": os.path.basename(args.checkpoint),
            "sha256": sha256(args.checkpoint),
            "license": "apache-2.0",
        },
        "sample_rate": 16000,
        "fbank": {  # Kaldi fbank, as kaldifeat / kaldi-native-fbank compute it for this model
            "num_mel_bins": 80,
            "frame_length_ms": 25.0,
            "frame_shift_ms": 10.0,
            "dither": 0.0,
            "snip_edges": False,
            "preemph_coeff": 0.97,
            "remove_dc_offset": True,
            "window_type": "povey",
            "round_to_power_of_two": True,
            "low_freq": 20.0,
            "high_freq": -400.0,
            "use_energy": False,
            "use_log_fbank": True,
            "use_power": True,
        },
        "encoder": {
            "num_encoder_layers": ints(args.num_encoder_layers),
            "downsampling_factor": ints(args.downsampling_factor),
            "feedforward_dim": ints(args.feedforward_dim),
            "num_heads": ints(args.num_heads),
            "encoder_dim": ints(args.encoder_dim),
            "encoder_unmasked_dim": ints(args.encoder_unmasked_dim),
            "cnn_module_kernel": ints(args.cnn_module_kernel),
            "query_head_dim": args.query_head_dim,
            "value_head_dim": args.value_head_dim,
            "pos_head_dim": args.pos_head_dim,
            "pos_dim": args.pos_dim,
            "output_downsampling_factor": 2,
            "causal": bool(args.causal),
        },
        "decoder": {
            "vocab_size": vocab_size,
            "decoder_dim": decoder_dim,
            "context_size": args.context_size,
            "blank_id": 0,
        },
        "joiner": {"joiner_dim": args.joiner_dim},
        "tokens": tokens,
    }
    if args.causal:
        config["encoder"]["chunk_size"] = args.chunk_size
        config["encoder"]["left_context_frames"] = args.left_context_frames

    os.makedirs(args.out, exist_ok=True)
    weights_path = os.path.join(args.out, "model.safetensors")
    save_file(weights, weights_path, metadata={"format": "pt", "source": args.source})
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")
    shutil.copyfile(args.bpe_model, os.path.join(args.out, "bpe.model"))
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(model_card(config, len(weights), sum(v.numel() for v in weights.values()), dropped))

    # the written weights read back equal to the checkpoint's, tensor by tensor
    back = load_file(weights_path)
    if back.keys() != weights.keys() or any(not torch.equal(back[k], weights[k]) for k in weights):
        raise SystemExit("model.safetensors does not read back equal to the checkpoint")

    params = sum(v.numel() for v in weights.values())
    print(f"{args.out}: {len(weights)} tensors, {params / 1e6:.1f} M parameters, {len(tokens)} tokens; "
          f"dropped {len(dropped)} training-only tensors; verified")


def model_card(config, n_tensors, n_params, dropped):
    src = config["source"]["repo"]
    enc = config["encoder"]
    dec = config["decoder"]
    fb = config["fbank"]
    training_only = ", ".join(f"`{k}`" for k in sorted(set(k.split(".")[0] for k in dropped)))
    return f"""---
license: apache-2.0
language: en
pipeline_tag: automatic-speech-recognition
tags: [zipformer, transducer, rnnt, {'streaming' if enc['causal'] else 'offline'}, icefall, k2, safetensors]
---

# {'Streaming ' if enc['causal'] else ''}Zipformer transducer (English)

{'Causal Zipformer transducer for streaming' if enc['causal'] else 'Zipformer transducer for offline (whole-utterance)'} speech recognition,
trained by the k2-fsa / icefall team on LibriSpeech (960 h).

Original checkpoint: [{src}](https://huggingface.co/{src})

## Model

| | |
|---|---|
| Architecture | Zipformer2 encoder, stateless decoder, joiner (RNN-T) |
| Parameters | {n_params / 1e6:.1f} M |
| Input | {fb['num_mel_bins']}-dim Kaldi fbank, {config['sample_rate'] // 1000} kHz |
| Output | {dec['vocab_size']} BPE tokens |
| {'Streaming' if enc['causal'] else 'Decoding'} | {f"chunks of {enc['chunk_size']} encoder frames (320 ms), {enc['left_context_frames']} frames of left context" if enc['causal'] else 'the whole utterance at once'} |

## Files

| File | |
|---|---|
| `model.safetensors` | weights, float32, {n_tensors} tensors with their original names |
| `config.json` | architecture, fbank {'and streaming ' if enc['causal'] else ''}settings, tokens |
| `bpe.model` | SentencePiece model |

## Notes

- The weights are the original checkpoint's, unchanged.
- Tensors used only in training ({training_only}) are left out.
- `config.json` records the sha256 of the original checkpoint.

## License

Apache-2.0, as the original checkpoint.
"""


if __name__ == "__main__":
    main()
