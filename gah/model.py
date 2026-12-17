"""Frozen Qwen2.5-VL runner with optional visual-token dropping.

All methods go through the same code path:
  1. the processor builds input_ids / pixel_values for the prompt;
  2. we embed text, run the vision encoder and scatter image features in;
  3. 3D M-RoPE positions are computed for the *full* sequence;
  4. image tokens marked as dropped (diff method) are removed from embeddings AND
     positions, so the kept tokens keep their original spatial positions;
  5. greedy decoding with a KV cache.
With nothing dropped this matches a cache-free forward of the stock HF model (see tests).
"""
import time

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .prompt import SYSTEM


def pick_device_dtype(device=None, dtype=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = "bfloat16" if device.startswith("cuda") else "float32"
    return device, getattr(torch, dtype) if isinstance(dtype, str) else dtype


class QwenRunner:
    def __init__(self, model_dir, device=None, dtype=None, attn="sdpa"):
        self.device, self.dtype = pick_device_dtype(device, dtype)
        # min/max pixels wide enough that our pre-sized images (multiples of 28) are never resized
        self.processor = AutoProcessor.from_pretrained(str(model_dir), min_pixels=56 * 56,
                                                       max_pixels=4096 * 28 * 28, use_fast=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_dir), dtype=self.dtype, attn_implementation=attn).to(self.device).eval()
        self.tok = self.processor.tokenizer
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        self.image_token_id = self.model.config.image_token_id

    # ---- text helpers --------------------------------------------------------------
    def count_tokens(self, text):
        return len(self.tok.encode(text, add_special_tokens=False))

    def truncate(self, text, n):
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) <= n:
            return text
        if n <= 0:
            return ""
        cut = self.tok.decode(ids[:n])
        # back off to a word boundary and re-check the count
        if " " in cut:
            cut = cut[: cut.rfind(" ")]
        while cut and self.count_tokens(cut) > n:
            cut = cut[: cut.rfind(" ")] if " " in cut else ""
        return cut.strip()

    # ---- generation ----------------------------------------------------------------
    def _build_inputs(self, content, images, system=SYSTEM):
        """content: list of {"type": "text"|"image", ...}; images: PIL list, in order."""
        user = []
        for it in content:
            if it["type"] == "image":
                user.append({"type": "image"})
            else:
                user.append({"type": "text", "text": it["text"]})
        msgs = []
        if system:
            msgs.append({"role": "system", "content": [{"type": "text", "text": system}]})
        msgs.append({"role": "user", "content": user})
        prompt = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=images or None, return_tensors="pt")
        if images:
            for im, g in zip(images, inputs["image_grid_thw"].tolist()):
                w, h = im.size
                if g != [1, h // 14, w // 14]:
                    raise RuntimeError(f"processor resized an image: {im.size} -> grid {g}")
        return inputs

    @torch.inference_mode()
    def generate(self, content, images, keep_masks=None, max_new_tokens=64, system=SYSTEM):
        """keep_masks: list aligned with images; each None or a bool array (h/28, w/28)."""
        dev = self.device
        cuda = dev.startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        inputs = self._build_inputs(content, images, system)
        input_ids = inputs["input_ids"].to(dev)
        m = self.model.model
        emb = m.get_input_embeddings()(input_ids)
        grid = None
        n_img_tokens = 0
        keep = torch.ones(input_ids.shape[1], dtype=torch.bool, device=dev)
        if images:
            grid = inputs["image_grid_thw"].to(dev)
            feats = m.get_image_features(inputs["pixel_values"].to(dev, self.dtype), grid)
            feats = torch.cat(feats, dim=0).to(emb.dtype)
            img_pos = (input_ids[0] == self.image_token_id).nonzero(as_tuple=True)[0]
            if img_pos.numel() != feats.shape[0]:
                raise RuntimeError(f"image tokens {img_pos.numel()} != features {feats.shape[0]}")
            emb[0, img_pos] = feats
            n_img_tokens = int(img_pos.numel())
            if keep_masks is not None:
                offset = 0
                for im, km in zip(images, keep_masks):
                    w, h = im.size
                    n = (w // 28) * (h // 28)
                    if km is not None:
                        km_t = torch.as_tensor(km.reshape(-1), dtype=torch.bool, device=dev)
                        assert km_t.numel() == n, (km_t.numel(), n)
                        keep[img_pos[offset:offset + n]] = km_t
                    offset += n
        pos, _ = m.get_rope_index(input_ids, image_grid_thw=grid, video_grid_thw=None,
                                  attention_mask=torch.ones_like(input_ids))
        emb = emb[:, keep]
        pos = pos[:, :, keep]
        L = emb.shape[1]
        lm = m.language_model
        out = lm(inputs_embeds=emb, position_ids=pos, use_cache=True,
                 cache_position=torch.arange(L, device=dev))
        logits = self.model.lm_head(out.last_hidden_state[:, -1, :])
        if cuda:
            torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0

        past = out.past_key_values
        next_pos = int(pos.max().item()) + 1
        generated = []
        for i in range(max_new_tokens):
            nxt = int(torch.argmax(logits, dim=-1).item())
            if nxt in self.eos:
                break
            generated.append(nxt)
            e = m.get_input_embeddings()(torch.tensor([[nxt]], device=dev))
            p = torch.full((3, 1, 1), next_pos + i, dtype=pos.dtype, device=dev)
            out = lm(inputs_embeds=e, position_ids=p, past_key_values=past, use_cache=True,
                     cache_position=torch.tensor([L + i], device=dev))
            past = out.past_key_values
            logits = self.model.lm_head(out.last_hidden_state[:, -1, :])
        if cuda:
            torch.cuda.synchronize()
        t_total = time.perf_counter() - t0
        text = self.tok.decode(generated, skip_special_tokens=True)
        return {
            "text": text,
            "token_ids": generated,
            "prompt_tokens": int(L),
            "prompt_tokens_before_drop": int(input_ids.shape[1]),
            "image_tokens_total": n_img_tokens,
            "image_tokens_kept": n_img_tokens - int((~keep).sum().item()),
            "new_tokens": len(generated),
            "prefill_s": t_prefill,
            "total_s": t_total,
            "peak_mem_mb": (torch.cuda.max_memory_allocated() / 2**20) if cuda else None,
        }

    @torch.inference_mode()
    def reference_logits(self, content, images, generated_ids, system=SYSTEM):
        """Logits from ONE cache-free forward pass of the stock HF model over prompt + generated
        tokens. Our incremental decoder must agree with this (see tests). Note: in
        transformers 4.57, `model.generate` for Qwen2.5-VL drifts from this by ~1-2 logits, so it
        is not used as the reference."""
        inputs = self._build_inputs(content, images, system).to(self.device)
        L = inputs["input_ids"].shape[1]
        ids = torch.cat([inputs["input_ids"], torch.tensor([generated_ids], device=self.device)], 1)
        out = self.model(input_ids=ids, pixel_values=inputs["pixel_values"],
                         image_grid_thw=inputs["image_grid_thw"], attention_mask=torch.ones_like(ids),
                         use_cache=False)
        return out.logits[0, L - 1:]
