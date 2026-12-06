from __future__ import annotations

COMPOSER_SEED = (
    "You write a retrieval caption. You see the reference image; the target image is the reference with the "
    "edit instruction applied. Write one short sentence describing the target image; a clip text encoder "
    "embeds that sentence to retrieve the target from a photo database. Output only the caption on a line "
    "starting \"edited description:\"."
)
COMPOSER_FUNCTION_HEADER = (
    "Apply all of the following rules (each is mandatory) when writing the retrieval caption:"
)
COMPOSER_EXAMPLE_HEADER = (
    "Here are example target descriptions written for other instructions; learn the style, do not copy "
    "their specific content:"
)
COMPOSER_INSTRUCTION_PREFIX = "Edit instruction: "
COMPOSER_MAX_TOKENS = 120

VERIFIER_TEMPLATE = (
    "You are a verifier for a composed image retrieval (CIR) task: given a reference image and an edit "
    "instruction, you judge whether a candidate image is the intended target.\n"
    "Picture1 is the reference image; Picture2 is the candidate image. Instruction: \"{relative_caption}\"\n"
    "{skill_bank}\n"
    "Decide whether Picture2 is a correct result of applying the instruction to Picture1, then output exactly "
    "one token: yes or no.\n"
    "Answer:\n"
)
VERIFIER_EXAMPLE_HEADER = "Examples:"
VERIFIER_TOP_LOGPROBS = 20
VERIFIER_ONLY_YES = 0.98
VERIFIER_ONLY_NO = 0.02

VERIFIER_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False, "add_vision_id": True}

CLIP_SPECS = {
    "b32": {
        "model": "ViT-B-32",
        "pretrained": "laion2b_s34b_b79k",
        "hf_repo": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "hf_file": "open_clip_model.safetensors",
        "sha256": "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6",
        "artifact_prefix": "ViT-B-32",
    },
    "l14": {
        "model": "ViT-L-14",
        "pretrained": "laion2b_s32b_b82k",
        "hf_repo": "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
        "hf_file": "open_clip_pytorch_model.safetensors",
        "sha256": "7d129ed747e0ed53e82dfcc140382b51be66b56e6a9bdc3258afd2846e3bb019",
        "artifact_prefix": "ViT-L-14",
    },
}
CLIP_TEXT_CONTEXT = 77
CLIP_TEXT_BATCH = 64
CLIP_IMAGE_BATCH = 64
REFERENCE_EXCLUSION_SCORE = -1e4
CANDIDATE_POOL_SIZE = 200

RRF_OFFSET = 1.0
RRF_WEIGHT_GRID = (0.0, 20.0, 0.5)

TARGET_MODEL = "qwen3-vl-8b"

IMAGE_TOKEN_FACTOR = 32
IMAGE_MIN_PIXELS = 65536
IMAGE_MAX_PIXELS = 16777216
