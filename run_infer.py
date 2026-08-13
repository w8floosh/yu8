"""YuE stage-1 (INT8 TensorCore) + stage-2 + codec pipeline, drop-in for
the official inference/infer.py but with the fast decoder as stage 1.

Usage (same CLI surface as YuE's infer.py):
    ../YuE/.venv/bin/python run_infer.py \\
        --int8-ckpt models/yue-s1-7b-cot-int8.safetensors \\
        --stage2_model ../YuE/models/YuE-s2-1B-general \\
        --genre_txt ../YuE/prompt_egs/genre.txt \\
        --lyrics_txt ../YuE/prompt_egs/lyrics.txt \\
        --run_n_segments 2 --output_dir output --seed 42
"""
from __future__ import annotations

import argparse
import copy
import os
import random
import sys
import uuid
from collections import Counter

import numpy as np
import torch
import torchaudio
from einops import rearrange
from omegaconf import OmegaConf
from tqdm import tqdm

import yue_tc
from yue_tc.decoder import Int8LlamaDecoder
from yue_tc.kernels import Int8Linear

INFERENCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/../YuE/inference"
sys.path.insert(0, INFERENCE_DIR)
sys.path.insert(0, os.path.join(INFERENCE_DIR, "xcodec_mini_infer"))
sys.path.insert(0, os.path.join(INFERENCE_DIR, "xcodec_mini_infer", "descriptaudiocodec"))

from codecmanipulator import CodecManipulator  # noqa: E402
from mmtokenizer import _MMSentencePieceTokenizer  # noqa: E402
from models.soundstream_hubert_new import SoundStream  # noqa: E402
from post_process_audio import replace_low_freq_with_energy_matched  # noqa: E402
from vocoder import build_codec_model, process_audio  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="YuE with TensorCore INT8 stage-1")
    p.add_argument("--int8-ckpt", type=str, required=True, help="Path to converted INT8 stage-1 checkpoint")
    p.add_argument("--stage2_model", type=str, default="m-a-p/YuE-s2-1B-general")
    p.add_argument("--stage2-int8-ckpt", type=str, default="",
                   help="INT8 stage-2 checkpoint (convert.py output); uses the fast decoder engine instead of transformers")
    p.add_argument("--cuda_idx", type=int, default=0)
    p.add_argument("--genre_txt", type=str, required=True)
    p.add_argument("--lyrics_txt", type=str, required=True)
    p.add_argument("--run_n_segments", type=int, default=2)
    p.add_argument("--stage2_batch_size", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=3000)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument("--guidance_scale", type=float, default=1.5)
    p.add_argument("--output_dir", type=str, default="../output")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kv-max-len", type=int, default=8192, help="Static KV length per branch (12GB-friendly; 16384 needs the GPU to itself)")
    p.add_argument("--skip-stage1", action="store_true", help="Reuse existing stage1 outputs (for stage2-only iteration)")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA graph capture")
    p.add_argument("--disable-offload-model", action="store_true", help="Keep stage-1 on GPU after stage 1")
    p.add_argument("--keep-intermediate", action="store_true")
    p.add_argument("--rescale", action="store_true")
    # ICL / inpainting flags kept for CLI parity (not used by the fast stage-1)
    p.add_argument("--use_audio_prompt", action="store_true")
    p.add_argument("--audio_prompt_path", type=str, default="")
    p.add_argument("--use_dual_tracks_prompt", action="store_true")
    p.add_argument("--vocal_track_prompt_path", type=str, default="")
    p.add_argument("--instrumental_track_prompt_path", type=str, default="")
    p.add_argument("--prompt_start_time", type=float, default=0.0)
    p.add_argument("--prompt_end_time", type=float, default=30.0)
    return p.parse_args()


def split_lyrics(text: str) -> list[str]:
    segments = re_split(text)
    structured = [f"[{seg[0]}]\n{seg[1].strip()}\n\n" for seg in segments]
    return structured


def re_split(text: str) -> list[tuple[str, str]]:
    pattern = r"\[(.*?)\]\n(.*?)(?=\n\n\[|$)"
    matches = __import__("re").findall(pattern, text, flags=__import__("re").DOTALL)
    return matches or [("verse", text)]


# ------------------------------------------------------------------- sampling

def block_mask_mask(vocab_size: int, ranges, device) -> torch.Tensor:
    mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    for a, b in ranges:
        mask[a:b] = True
    return mask


def apply_processors(logits: torch.Tensor, seq: torch.Tensor, penalty: float,
                     mask: torch.Tensor) -> torch.Tensor:
    """logits: [vocab] (or [1, vocab]); returns same shape."""
    flat = logits.shape[0] == 1 and logits.dim() == 2
    if flat:
        logits = logits[0]
    logits = logits.masked_fill_(mask, -float("inf"))
    if penalty != 1.0:
        seen = torch.unique(seq)
        vals = logits[seen]
        penalized = torch.where(vals > 0, vals / penalty, vals * penalty)
        logits = logits.index_copy_(0, seen, penalized)
    return logits.unsqueeze(0) if flat else logits


def sample_token(logits: torch.Tensor, top_p: float, temperature: float) -> int:
    logits = logits.float().squeeze(0)
    if temperature != 1.0:
        logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    sorted_p, idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_p, dim=-1)
    sorted_p = torch.where((cum - sorted_p) > top_p, 0.0, sorted_p)
    s = sorted_p.sum()
    if s > 0:
        sorted_p = sorted_p / s
    t = torch.multinomial(sorted_p, 1)
    return idx[t].item()


# ---------------------------------------------------------------- stage 1

def stage1_generate(decoder: Int8LlamaDecoder, input_ids: torch.Tensor,
                    max_new_tokens: int, guidance_scale: float, top_p: float,
                    temperature: float, penalty: float, eos_id: int,
                    mask: torch.Tensor, use_graph: bool) -> torch.Tensor:
    L = input_ids.shape[1]
    logits = decoder.prefill(input_ids)
    merged = (guidance_scale * logits[0] - (guidance_scale - 1.0) * logits[1]).contiguous()
    merged = apply_processors(merged, input_ids[0], penalty, mask)
    tok = sample_token(merged, top_p, temperature)

    if use_graph and decoder.graph is None:
        decoder.warmup_decode(3)
        decoder.seqlens.copy_(torch.tensor([L, 1], dtype=torch.int32, device=decoder.seqlens.device))
        decoder.capture_graph()

    generated = [tok]
    tok_t = torch.empty(2, dtype=torch.int64, device=input_ids.device)
    hist = input_ids[0]
    for _ in range(max_new_tokens - 1):
        if tok == eos_id:
            break
        tok_t.fill_(tok)
        if use_graph and decoder.graph is not None:
            logits = decoder.replay_step(tok_t)
        else:
            logits = decoder.decode_step(tok_t)
        merged = (guidance_scale * logits[0] - (guidance_scale - 1.0) * logits[1]).contiguous()
        merged = apply_processors(merged, hist, penalty, mask)
        tok = sample_token(merged, top_p, temperature)
        generated.append(tok)
        hist = torch.cat([hist, tok_t[:1]])
    return torch.cat([input_ids, torch.tensor(generated, device=input_ids.device, dtype=torch.int64).unsqueeze(0)], dim=1)


def main():
    args = parse_args()
    for attr in ("int8_ckpt", "stage2_int8_ckpt", "genre_txt", "lyrics_txt", "stage2_model", "output_dir"):
        if getattr(args, attr):
            setattr(args, attr, os.path.abspath(getattr(args, attr)))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(f"cuda:{args.cuda_idx}" if torch.cuda.is_available() else "cpu")

    os.chdir(INFERENCE_DIR)  # mmtokenizer paths are relative to the YuE inference dir
    mmtokenizer = _MMSentencePieceTokenizer("./mm_tokenizer_v0.2_hf/tokenizer.model")
    codectool = CodecManipulator("xcodec", 0, 1)
    codectool_stage2 = CodecManipulator("xcodec", 0, 8)

    with open(args.genre_txt) as f:
        genres = f.read().strip()
    with open(args.lyrics_txt) as f:
        lyrics = split_lyrics(f.read())
    full_lyrics = "\n".join(lyrics)
    prompt_texts = [f"Generate music from the given lyrics segment by segment.\n[Genre] {genres}\n{full_lyrics}"]
    prompt_texts += lyrics

    start_of_segment = mmtokenizer.tokenize("[start_of_segment]")
    end_of_segment = mmtokenizer.tokenize("[end_of_segment]")
    run_n_segments = min(args.run_n_segments + 1, len(lyrics))
    max_new_tokens = args.max_new_tokens
    top_p, temperature = 0.93, 1.0
    max_context = args.kv_max_len - max_new_tokens - 1

    random_id = uuid.uuid4()
    output_dir = os.path.abspath(args.output_dir)
    stage1_output_dir = os.path.join(output_dir, "stage1")
    stage2_output_dir = os.path.join(output_dir, "stage2")
    os.makedirs(stage1_output_dir, exist_ok=True)
    os.makedirs(stage2_output_dir, exist_ok=True)

    # ---- load INT8 stage-1 decoder
    decoder = Int8LlamaDecoder.from_ckpt(args.int8_ckpt, max_len=args.kv_max_len)
    decoder = decoder.to(device).eval()
    mask = block_mask_mask(decoder.cfg.vocab_size, [(0, 32002), (32016, 32016)], device)

    if args.skip_stage1:
        import glob
        v = sorted(glob.glob(os.path.join(stage1_output_dir, "*_vtrack.npy")))
        i_tracks = sorted(glob.glob(os.path.join(stage1_output_dir, "*_itrack.npy")))
        if not v or not i_tracks:
            raise FileNotFoundError("--skip-stage1 but no saved stage1 tracks in " + stage1_output_dir)
        stage1_output_set = [v[-1], i_tracks[-1]]
        print("reusing stage1:", stage1_output_set)
    else:
        raw_output = None
        for i, p in enumerate(tqdm(prompt_texts[:run_n_segments], desc="Stage1 inference...")):
            section_text = p.replace("[start_of_segment]", "").replace("[end_of_segment]", "")
            guidance_scale = 1.5 if i <= 1 else 1.2
            if i == 0:
                continue
            if i == 1:
                head_id = mmtokenizer.tokenize(prompt_texts[0])
                prompt_ids = head_id + start_of_segment + mmtokenizer.tokenize(section_text) + [mmtokenizer.soa] + codectool.sep_ids
            else:
                prompt_ids = end_of_segment + start_of_segment + mmtokenizer.tokenize(section_text) + [mmtokenizer.soa] + codectool.sep_ids
            prompt_ids = torch.as_tensor(prompt_ids).unsqueeze(0).to(device)
            input_ids = torch.cat([raw_output, prompt_ids], dim=1) if i > 1 else prompt_ids
            if input_ids.shape[-1] > max_context:
                print(f"Section {i}: output length {input_ids.shape[-1]} exceeding context {max_context}, using last {max_context} tokens.")
                input_ids = input_ids[:, -max_context:]
            output_seq = stage1_generate(decoder, input_ids, max_new_tokens, guidance_scale,
                                         top_p, temperature, args.repetition_penalty,
                                         mmtokenizer.eoa, mask, use_graph=not args.no_cuda_graph)
            if output_seq[0][-1].item() != mmtokenizer.eoa:
                output_seq = torch.cat([output_seq, torch.tensor([[mmtokenizer.eoa]]).to(device)], dim=1)
            if i > 1:
                raw_output = torch.cat([raw_output, prompt_ids, output_seq[:, input_ids.shape[-1]:]], dim=1)
            else:
                raw_output = output_seq

        # ---- extract vocal / instrumental token tracks
        ids = raw_output[0].cpu().numpy()
        soa_idx = np.where(ids == mmtokenizer.soa)[0].tolist()
        eoa_idx = np.where(ids == mmtokenizer.eoa)[0].tolist()
        if len(soa_idx) != len(eoa_idx):
            raise ValueError(f"invalid pairs of soa and eoa, Num of soa: {len(soa_idx)}, Num of eoa: {len(eoa_idx)}")
        vocals, instrumentals = [], []
        for a, b in zip(soa_idx, eoa_idx):
            codec_ids = ids[a + 1:b]
            if codec_ids[0] == 32016:
                codec_ids = codec_ids[1:]
            codec_ids = codec_ids[:2 * (codec_ids.shape[0] // 2)]
            interleaved = rearrange(codec_ids, "(n b) -> b n", b=2)
            vocals.append(codectool.ids2npy(interleaved[0]))
            instrumentals.append(codectool.ids2npy(interleaved[1]))
        vocals = np.concatenate(vocals, axis=1)
        instrumentals = np.concatenate(instrumentals, axis=1)
        tag = f"{genres.replace(' ', '-')}_tp{top_p}_T{temperature}_rp{args.repetition_penalty}_maxtk{max_new_tokens}_{random_id}".replace(".", "@")
        vocal_path = os.path.join(stage1_output_dir, f"{tag}_vtrack.npy")
        inst_path = os.path.join(stage1_output_dir, f"{tag}_itrack.npy")
        np.save(vocal_path, vocals)
        np.save(inst_path, instrumentals)
        stage1_output_set = [vocal_path, inst_path]

    # ---- free VRAM for stage 2
    if not args.disable_offload_model:
        decoder.cpu()
        torch.cuda.empty_cache()

    # ---- stage 2
    int8_decoder = None
    if args.stage2_int8_ckpt:
        print("Stage 2 inference (INT8 decoder engine)...")
        int8_decoder = Int8LlamaDecoder.from_ckpt(
            args.stage2_int8_ckpt, max_len=4096, batch_size=args.stage2_batch_size)
        int8_decoder = int8_decoder.to(device).eval()
    else:
        from transformers import AutoModelForCausalLM

        print("Stage 2 inference...")
        model_stage2 = AutoModelForCausalLM.from_pretrained(
            args.stage2_model, torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2")
        model_stage2.to(device)
        model_stage2.eval()

    model_config = OmegaConf.load(os.path.join(INFERENCE_DIR, "xcodec_mini_infer/final_ckpt/config.yaml"))
    codec_model = eval(model_config.generator.name)(**model_config.generator.config).to(device)
    parameter_dict = torch.load(os.path.join(INFERENCE_DIR, "xcodec_mini_infer/final_ckpt/ckpt_00360000.pth"),
                                map_location="cpu", weights_only=False)
    codec_model.load_state_dict(parameter_dict["codec_model"])
    codec_model.to(device)
    codec_model.eval()

    SILENCE = 45798  # xcodec code 464 in token space (YuE-UI's silence padding)

    def stage2_generate_batch_int8(decoder, prompt_ids, codec_ids, trim_frames):
        """Teacher-forced refinement via the INT8 decoder engine (CUDA graph).

        The decoder's KV cache is sized for its max batch; the final segment
        batch may be smaller, so pad up to that size (duplicated rows) and
        return only the real rows.
        """
        B = prompt_ids.shape[0]
        if B < decoder.batch_size:
            pad = decoder.batch_size - B
            prompt_ids = np.concatenate([prompt_ids, np.repeat(prompt_ids[:1], pad, axis=0)], axis=0)
            codec_ids = np.concatenate([codec_ids, np.repeat(codec_ids[:1], pad, axis=0)], axis=0)
            trim_frames = trim_frames + [0] * pad
        prompt_t = torch.as_tensor(prompt_ids).to(device)
        codec_t = torch.as_tensor(codec_ids).to(device)
        decoder.prefill_batch(prompt_t)
        if decoder.graph is None:
            decoder.warmup_decode(3)
            decoder.seqlens.fill_(prompt_t.shape[1])
            decoder.capture_graph()
        per_row = [[] for _ in range(decoder.batch_size)]
        for f in range(codec_t.shape[1]):
            logits = decoder.replay_step(codec_t[:, f])
            toks = [codec_t[:, f]]
            for _ in range(7):
                t = logits[:, 46358:53526].argmax(dim=-1) + 46358
                toks.append(t)
                logits = decoder.replay_step(t)
            frame = torch.stack(toks)  # [8, batch_size]
            for b in range(decoder.batch_size):
                per_row[b].append(frame[:, b])
        streams = [torch.stack(per_row[b]).reshape(-1).cpu().numpy() for b in range(decoder.batch_size)]
        for b in range(decoder.batch_size):
            streams[b] = streams[b][:8 * trim_frames[b]]
        return streams[:B]

    def stage2_generate_batch(model, prompt_ids, codec_ids, trim_frames):
        """Continuous teacher-forced decode for a batch of equal-length segments.

        prompt_ids: [B, L] token ids (already offset), codec_ids: [B, F] offset
        codebook-0 tokens, trim_frames: [B] real frame count per row (silence
        padding is trimmed after generation). One loop for the whole batch --
        stock YuE issued one generate() call per frame; YuE-UI batches all
        segments that fit the KV budget.
        """
        B = prompt_ids.shape[0]
        prompt_t = torch.as_tensor(prompt_ids).to(device)
        codec_t = torch.as_tensor(codec_ids).to(device)
        with torch.no_grad():
            out = model(input_ids=prompt_t, use_cache=True)
            cache = out.past_key_values
            per_row = [[] for _ in range(B)]
            for f in range(codec_t.shape[1]):
                # teacher-forced stage-1 codebook token
                out = model(input_ids=codec_t[:, f:f + 1], past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                logits = out.logits[:, -1]
                toks = [codec_t[:, f]]
                for _ in range(7):
                    # slice the allowed token window instead of masking
                    t = logits[:, 46358:53526].argmax(dim=-1) + 46358
                    toks.append(t)
                    out = model(input_ids=t.unsqueeze(1), past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    logits = out.logits[:, -1]
                frame = torch.stack(toks)  # [8, B]
                for b in range(B):
                    per_row[b].append(frame[:, b])
        streams = [torch.stack(per_row[b]).reshape(-1).cpu().numpy() for b in range(B)]
        for b in range(B):
            streams[b] = streams[b][:8 * trim_frames[b]]  # drop silence-padded frames
        return streams

    def stage2_inference(model, stage1_output_set, batch_size=4, int8_decoder=None):
        stage2_result = []
        tracks = []
        for path in stage1_output_set:
            out_fn = os.path.join(stage2_output_dir, os.path.basename(path))
            if os.path.exists(out_fn):
                print(f"{out_fn} stage2 has done.")
                stage2_result.append(out_fn)
                continue
            tracks.append((out_fn, np.load(path).astype(np.int32)))
        if not tracks:
            return stage2_result

        # Collect all 6s segments from every track (YuE-UI style), silence-padding
        # the trailing partial segment instead of dropping it.
        segments = []  # (track_idx, seg_order, true_frames, codec_offset [1, L])
        for ti, (_, prompt) in enumerate(tracks):
            n_full = prompt.shape[-1] // 50 // 6 * 6 * 50
            for s in range(0, n_full, 300):
                seg = prompt[:, s:s + 300]
                off = codectool.offset_tok_ids(seg, global_offset=codectool.global_offset,
                                               codebook_size=codectool.codebook_size,
                                               num_codebooks=codectool.num_codebooks).astype(np.int32)
                segments.append((ti, s // 300, 300, off))
            rem = prompt.shape[-1] - n_full
            if rem > 0:
                off = codectool.offset_tok_ids(prompt[:, n_full:], global_offset=codectool.global_offset,
                                               codebook_size=codectool.codebook_size,
                                               num_codebooks=codectool.num_codebooks).astype(np.int32)
                off = np.concatenate([off, np.full((1, 300 - rem), SILENCE, dtype=np.int32)], axis=1)
                segments.append((ti, n_full // 300, rem, off))

        out_streams = {ti: [] for ti in range(len(tracks))}
        gen_fn = stage2_generate_batch_int8 if int8_decoder is not None else stage2_generate_batch
        for b0 in range(0, len(segments), batch_size):
            batch = segments[b0:b0 + batch_size]
            prompt_ids = np.stack([
                np.concatenate([[mmtokenizer.soa, mmtokenizer.stage_1],
                                off.flatten(), [mmtokenizer.stage_2]]).astype(np.int32)
                for (_, _, _, off) in batch])
            codec_ids = np.stack([off[0] for (_, _, _, off) in batch])
            trim = [tf for (_, _, tf, _) in batch]
            if int8_decoder is not None:
                streams = gen_fn(int8_decoder, prompt_ids, codec_ids, trim)
            else:
                streams = gen_fn(model, prompt_ids, codec_ids, trim)
            for (ti, so, _, _), stream in zip(batch, streams):
                out_streams[ti].append((so, stream))

        for ti, (out_fn, _) in enumerate(tracks):
            parts = sorted(out_streams[ti], key=lambda x: x[0])
            stream = np.concatenate([p[1] for p in parts]) if parts else np.array([], dtype=np.int32)
            output = codectool_stage2.ids2npy(stream)
            fixed = copy.deepcopy(output)
            for i, line in enumerate(output):
                for j, element in enumerate(line):
                    if element < 0 or element > 1023:
                        most = sorted(Counter(line).items(), key=lambda x: x[1], reverse=True)[0][0]
                        fixed[i, j] = most
            np.save(out_fn, fixed)
            stage2_result.append(out_fn)
        return stage2_result

    stage2_result = stage2_inference(
        model_stage2 if int8_decoder is None else None,
        stage1_output_set, batch_size=args.stage2_batch_size, int8_decoder=int8_decoder)
    print("Stage 2 DONE.\n")

    # Free the stage-2 model before the codec decode/mix (the long-track
    # conv1d needs the VRAM; official YuE offloads stage-1 but not stage-2).
    if int8_decoder is not None:
        int8_decoder.cpu()
    else:
        model_stage2.cpu()
    torch.cuda.empty_cache()

    # ---- mix tracks at 16 kHz, then vocoder-upsample to 48 kHz
    import soundfile as sf

    def save_audio(wav, path, sample_rate, rescale=False):
        folder = os.path.dirname(path)
        if not os.path.exists(folder):
            os.makedirs(folder)
        limit = 0.99
        max_val = wav.abs().max()
        wav = wav * min(limit / max_val, 1) if rescale else wav.clamp(-limit, limit)
        torchaudio.save(str(path), wav, sample_rate=sample_rate, encoding="PCM_S", bits_per_sample=16)

    recons_dir = os.path.join(output_dir, "recons")
    recons_mix_dir = os.path.join(recons_dir, "mix")
    os.makedirs(recons_mix_dir, exist_ok=True)
    tracks = []
    for npy in stage2_result:
        codec_result = np.load(npy)
        with torch.no_grad():
            decoded = codec_model.decode(
                torch.as_tensor(codec_result.astype(np.int16), dtype=torch.long)
                .unsqueeze(0).permute(1, 0, 2).to(device))
        decoded = decoded.cpu().squeeze(0)
        save_path = os.path.join(recons_dir, os.path.splitext(os.path.basename(npy))[0] + ".mp3")
        tracks.append(save_path)
        save_audio(decoded, save_path, 16000)

    for inst_path in tracks:
        if "_itrack" not in inst_path:
            continue
        vocal_path = inst_path.replace("_itrack", "_vtrack")
        if not os.path.exists(vocal_path):
            continue
        recons_mix = os.path.join(recons_mix_dir, os.path.basename(inst_path).replace("_itrack", "_mixed"))
        vocal_stem, sr = sf.read(vocal_path)
        instrumental_stem, _ = sf.read(inst_path)
        mix_stem = vocal_stem + instrumental_stem
        sf.write(recons_mix, mix_stem, sr)

    vocal_decoder, inst_decoder = build_codec_model(
        os.path.join(INFERENCE_DIR, "xcodec_mini_infer/decoders/config.yaml"),
        os.path.join(INFERENCE_DIR, "xcodec_mini_infer/decoders/decoder_131000.pth"),
        os.path.join(INFERENCE_DIR, "xcodec_mini_infer/decoders/decoder_151000.pth"),
    )
    vocoder_output_dir = os.path.join(output_dir, "vocoder")
    vocoder_stems_dir = os.path.join(vocoder_output_dir, "stems")
    vocoder_mix_dir = os.path.join(vocoder_output_dir, "mix")
    os.makedirs(vocoder_mix_dir, exist_ok=True)
    os.makedirs(vocoder_stems_dir, exist_ok=True)
    for npy in stage2_result:
        if "_itrack" in npy:
            instrumental_output = process_audio(
                npy, os.path.join(vocoder_stems_dir, "itrack.mp3"),
                args.rescale, args, inst_decoder, codec_model)
        else:
            vocal_output = process_audio(
                npy, os.path.join(vocoder_stems_dir, "vtrack.mp3"),
                args.rescale, args, vocal_decoder, codec_model)
    mix_output = instrumental_output + vocal_output
    vocoder_mix = os.path.join(vocoder_mix_dir, os.path.basename(recons_mix))
    save_audio(mix_output, vocoder_mix, 44100, args.rescale)
    print(f"Created mix: {vocoder_mix}")
    replace_low_freq_with_energy_matched(
        a_file=recons_mix, b_file=vocoder_mix,
        c_file=os.path.join(output_dir, os.path.basename(recons_mix)),
        cutoff_freq=5500.0,
    )
    print(f"Done. Outputs in {output_dir}")


if __name__ == "__main__":
    main()
