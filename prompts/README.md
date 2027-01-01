# Prompts

- `composer_target_description.txt` and `verifier_candidate_verification.txt` show the two
  inference prompts exactly as the pipeline sends them, rendered from
  `src/skillcir/constants.py`; bracketed fields are placeholders. The pipeline reads the
  constants, not these files, and `tests/test_prompt_files.py` fails if the files and the
  constants differ.
  - Composer: the learned plan, functions, and examples come first in the system message, the
    initial prompt last; the user message is the reference image followed by the edit
    instruction. An empty skillbank leaves only the initial prompt.
  - Verifier: one user message with the reference image, the candidate image, and the text.
    The chat template is called with `add_vision_id`, which labels the two images
    "Picture 1:" and "Picture 2:". An empty skillbank leaves an empty line in its place.
- The Stage-1 prompts are in `src/skillcir/stage1_prompts.py` (target and fact checks,
  best-versus-worst caption contrasts, rule induction and cleanup, grouping, audits, naming,
  plan construction). `skillcir validate` fails if they change.
