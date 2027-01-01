<div align="center">

# SkillCIR (AAAI 2027)

### A Unified Framework for Skillbank Learning and Skillbank-Guided Inference in Composed Image Retrieval

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f6feb)](https://aaai.org/conference/aaai/aaai-27/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![MLLM](https://img.shields.io/badge/%F0%9F%A4%97%20MLLM-Qwen3--VL--8B--Instruct-ffd21e)](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
[![CLIP](https://img.shields.io/badge/CLIP-ViT--B%2F32%20%7C%20ViT--L%2F14-ff7f0e)](https://github.com/mlfoundations/open_clip)
[![vLLM](https://img.shields.io/badge/Serving-vLLM-30a14e)](https://github.com/vllm-project/vllm)

</div>

📄 **Paper**: [PDF](assets/SkillCIR.pdf) (arXiv version coming soon)

## 🔥 News

- **[2026/12]** Paper PDF is available in this repository.
- **[2026/12]** Code and the skillbanks used in the paper are released.
- **[2026/12]** SkillCIR is accepted to AAAI 2027.

## 🔎 Overview

<p align="center">
  <img src="assets/framework.png" alt="SkillCIR framework" width="100%">
</p>

SkillCIR is training-free. A frozen MLLM serves as the Composer and the Verifier, and each
role follows its own skillbank. Stage 1 builds candidate skills from retrieval trajectories,
Stage 2 keeps the skills that improve retrieval on a few labeled queries, and Stage 3 uses the
frozen skillbanks at test time.

## 🛠️ Installation

```bash
pip install -e .
```

Serve Qwen3-VL-8B-Instruct with vLLM:

```bash
VLLM_BATCH_INVARIANT=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 \
vllm serve Qwen/Qwen3-VL-8B-Instruct --served-model-name qwen3-vl-8b --port 8351 \
  --max-model-len 18432 --max-num-seqs 8 --limit-mm-per-prompt '{"image":2}' \
  --attention-backend FLASH_ATTN --no-enable-prefix-caching --enforce-eager \
  --max-logprobs 25 --allowed-local-media-path DATA
```

## 📂 Data

Download [CIRCO](https://github.com/miccunifi/CIRCO), [CIRR](https://github.com/Cuberick-Orion/CIRR)
and [Fashion-IQ](https://github.com/XiaoxiaoGuo/fashion-iq), and arrange them as follows:

```text
DATA/
├── CIRCO/
│   ├── annotations/{val,test}.json
│   └── COCO2017_unlabeled/unlabeled2017/*.jpg
├── CIRR/
│   ├── cirr/captions/cap.rc2.{val,test1}.json
│   └── {dev,test1}/*.png
└── fashionIQ_dataset/
    ├── captions/cap.{dress,shirt,toptee}.{train,val}.json
    └── images/*.png
```

`CLIP_CKPT` below is `open_clip_pytorch_model.safetensors` from
[laion/CLIP-ViT-L-14-laion2B-s32B-b82K](https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K)
(`--backbone l14`); for `--backbone b32`, use `open_clip_model.safetensors` from
[laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K).

> 📌 **Note:** the `shared_concept` annotation of CIRCO is not used.

## 🚀 Inference

```bash
skillcir build-index --benchmark circo --split val --backbone l14 \
  --data-root DATA --clip-checkpoint CLIP_CKPT
skillcir run --benchmark circo --backbone l14 \
  --composer-bank skillbanks/l14/circo_composer.json \
  --verifier-bank skillbanks/l14/circo_verifier.json \
  --data-root DATA --clip-checkpoint CLIP_CKPT \
  --endpoints 8351 --weight 2.0 --workdir runs/circo
```

- **CIRR**: index `--split test` and serve with `--max-model-len 34816`, since a few original images are large.
- **Fashion-IQ**: use `--benchmark fashioniq --category dress` (or `shirt`, `toptee`) and `--split val`.
- The fusion weight of each setting is in [`configs/paper_settings.json`](configs/paper_settings.json).

## 📦 Skillbanks

**Note:** As the skills are summarized from experience by an LLM, the learned skillbanks may vary slightly across runs. We provide ours as a reference version. As is common for LLM-based methods, reproduced results may also differ slightly (about 1–2 points), since MLLM outputs are discrete text whose wording can vary a little between runs.

The skillbanks used in the paper with CLIP ViT-L/14:

| Dataset | Composer | Verifier |
|:--|:--:|:--:|
| CIRCO | [circo_composer](skillbanks/l14/circo_composer.json) | [circo_verifier](skillbanks/l14/circo_verifier.json) |
| CIRR | [cirr_composer](skillbanks/l14/cirr_composer.json) | [cirr_verifier](skillbanks/l14/cirr_verifier.json) |
| Fashion-IQ Dress | [dress_composer](skillbanks/l14/fashioniq_dress_composer.json) | [dress_verifier](skillbanks/l14/fashioniq_dress_verifier.json) |
| Fashion-IQ Shirt | [shirt_composer](skillbanks/l14/fashioniq_shirt_composer.json) | [shirt_verifier](skillbanks/l14/fashioniq_shirt_verifier.json) |
| Fashion-IQ Toptee | [toptee_composer](skillbanks/l14/fashioniq_toptee_composer.json) | [toptee_verifier](skillbanks/l14/fashioniq_toptee_verifier.json) |

## 🧠 Learning Skillbanks

`skillcir stage1` induces candidate skills with an LLM behind an OpenAI-compatible endpoint
(`--teacher-url`, key in `TEACHER_API_KEY`), and `skillcir learn` selects the skillbanks from
them. Run `skillcir <command> -h` for the options.

## 📄 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{ma2027skillcir,
  title={SkillCIR: A Unified Framework for Skillbank Learning and Skillbank-Guided Inference in Composed Image Retrieval},
  author={Ma, Yuxiang and Wang, Tianyue and Chen, Yan and Hua, Zhenglin and Xie, Yutong and Tang, Xinyu and Guo, Haiyun and Jia, Yuheng},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
