from __future__ import annotations

CLIP_LABELS = {"b32": "vit-b/32", "l14": "vit-l/14"}

TARGET_CHECK = ("The first image is a reference photo.\n"
                "The second image is a candidate target photo.\n"
                "An edit instruction describes how a desired target differs from the reference:\n"
                "  Instruction: \"{instr}\"\n"
                "Judged as an image-retrieval target, is the second image a reasonable correct result of applying "
                "that instruction to the reference?\n"
                "Answer on the first line exactly 'verdict: yes' or 'verdict: no'.")

CIRCO_FACT = ("Note: a query may have several correct target images sharing one intended concept; a good "
              "caption should retrieve as many of them as possible.\n\n")

CONTRAST_MAP = (
    "Below are retrieval-caption cases.\n"
    "In each case, several captions were written for the same edit instruction applied to the same "
    "reference image, from the same writer — so the only difference between them is how they are worded.\n"
    "A clip (vit-b/32) text encoder then retrieved the intended target image(s).\n"
    "The best caption retrieved the most targets; the three worst retrieved the fewest.\n\n"
    "{body}\n\n"
    "{circo}Do two things:\n"
    "(a) Look across all the worst captions (within and across cases) and find what they have in common — "
    "the shared way(s) of wording that systematically made clip retrieve fewer targets.\n"
    "(b) Look at the best captions and reason why their wording retrieved targets better.\n\n"
    "Reason about how clip's text encoder turns wording into a vector.\n"
    "Then generalise into 5-10 concrete rules a rewriter should always follow.\n"
    "Constraints on the rules: (1) each rule must be executable at inference time from only the reference "
    "image + the edit instruction (never the target image or any retrieval result); (2) state each rule "
    "generally — do not name any specific object, colour, or attribute value taken from the examples.\n"
    "Discover the failure modes and good practices yourself from the contrasts; I am not giving you a list of them.\n\n"
    "Output the (a) shared-failure analysis and (b) why-best analysis first, then a line 'rules:', "
    "then the numbered rules.")

CONTRAST_RED = (
    "Here are candidate rule-sets, each generalised from a different batch of best-vs-3-worst caption "
    "contrasts (same-query wording differences that changed clip retrieval):\n\n"
    "{body}\n\n"
    "Merge them into one consolidated set of 6-12 rules a rewriter always follows.\n"
    "Collapse rules that give the same advice worded differently into a single rule; keep only rules "
    "grounded in what actually separated best captions from the shared worst failure modes.\n"
    "Every rule must be executable at inference from only the reference image + edit instruction, and stated "
    "generally (no specific object/colour/attribute value).\n"
    "Output only the numbered rules.")

CONFLICT = (
    "Below is a set of rules for clip-retrieval caption rewriting:\n\n"
    "{rules}\n\n"
    "Find (a) any two rules that contradict each other (two rules giving opposite advice about the same "
    "wording choice), and (b) any two that are redundant (same advice worded differently).\n"
    "Resolve: when two rules conflict, keep the one better grounded in clip retrieval effectiveness and "
    "delete or merge the other; merge duplicates into one rule.\n"
    "Every remaining rule must stay general (no specific object/colour value) and be executable at inference "
    "from only the reference image + the edit instruction.\n"
    "Do not add new advice.\n"
    "Output only the cleaned numbered rules.")

PLAN_FROM_FUNC = (
    "Task: given a reference image and a short edit instruction, a writer produces one caption; a clip "
    "(vit-b/32) text encoder embeds that caption to retrieve the intended target image(s) from a photo "
    "database.\n\n"
    "{circo}The writer must satisfy all of the following learned rules:\n{rules}\n\n"
    "Write one ordered procedure the writer follows every time to turn (reference image + edit instruction) "
    "into the caption, so that the rules above are naturally satisfied.\n"
    "Each step = one concrete action executable at inference from only the reference image + the edit "
    "instruction (never the target image or any retrieval result).\n"
    "Describe actions in order (what to do first, next, and so on), not static properties of the caption.\n"
    "The last step must output the final one-sentence caption on a line starting exactly 'edited description:'.\n"
    "No specific object/colour/attribute value.\n"
    "Output only 'step 1: ... / step 2: ...' (3-5 steps).")

RULE_COUNT_REPAIR = ("Consolidate the rules below into exactly 6-12 nonredundant numbered rules. "
                     "Preserve their advice, resolve conflicts, add no new advice, "
                     "and output only the numbered rules.\n\n")

PLAN_STEP_REPAIR = ("Rewrite this procedure as exactly 3-5 ordered steps, preserving its content. "
                    "Output only lines beginning step 1:, step 2:, and so on.\n\n")

FUNC_PRE = "Apply all of the following rules (each is mandatory) when writing the retrieval caption:\n"
PLAN_PRE = "You are a retrieval caption writer. Follow this learned procedure step by step:\n"

FACT_CHECK_TARGET = (
    "You are auditing dataset quality for a composed image retrieval task. "
    "You are shown a reference image and a candidate image that the dataset labels "
    "as a correct retrieval target. An edit instruction describes how the target differs "
    "from the reference.\n"
    'Edit instruction: "{t_mod}"\n'
    "The intended target = the reference image with this instruction applied.\n"
    "Judge independently: is the candidate a reasonable target for this instruction applied "
    "to the reference? (It need not be the only valid target, just a plausible one.)\n"
    "Answer in exactly this format, nothing else:\n"
    "Verdict: yes or no\n"
    "Reason: one sentence stating what in the candidate does or does not satisfy the instruction "
    "relative to the reference."
)

FACT_CHECK_CANDIDATE = (
    "You are auditing dataset quality for a composed image retrieval task. "
    "You are shown a reference image and a candidate image. "
    "An edit instruction describes how the target differs "
    "from the reference.\n"
    'Edit instruction: "{t_mod}"\n'
    "The intended target = the reference image with this instruction applied.\n"
    "Judge independently: is the candidate a reasonable target for this instruction applied "
    "to the reference? (It need not be the only valid target, just a plausible one.)\n"
    "Answer in exactly this format, nothing else:\n"
    "Verdict: yes or no\n"
    "Reason: one sentence stating what in the candidate does or does not satisfy the instruction "
    "relative to the reference."
)

FACT_CHECK_REFERENCE_LABEL = "Reference image (Picture1):"
FACT_CHECK_CANDIDATE_LABEL = "Candidate image (Picture2):"

RATIONALE = ('You answered "{ans}" for Picture2 with confidence p(yes)={p:.2f} '
             '(0-1 scale: 1 = Picture2 is certainly the intended target, 0 = certainly not). '
             'In 2-3 short sentences explain: (1) the key content you actually see in Picture2; '
             '(2) what the instruction requires; '
             '(3) why your confidence is {p:.2f} — what supports it and what holds it back.')

MECH = (
    "You are auditing a frozen yes/no verifier used for composed image retrieval (CIR). "
    "The verifier is shown a reference image and an edit instruction; for each candidate image it "
    "outputs a probability p(yes) that the candidate is the intended target. Candidates are ranked "
    "by p(yes) descending (higher p(yes) = ranked higher; when candidates both score low, the one "
    "ranked higher was judged marginally closer to yes). A retrieval fails when a correct target is "
    "ranked below a wrong candidate. You are shown the verifier's own explanation (and its confidence "
    "p(yes)) for each image, plus an independent fact-check confirming the correct target does satisfy "
    "the instruction.")

ALLOWANCE_CASE = (
    "\n\nOne case where the verifier misjudged. "
    "Image1 = the reference image. Instruction: \"{t_mod}\".\n"
    "Image2 = the image that actually is the correct target of this instruction. The verifier gave "
    "Image2 a low score p(yes)={p:.2f} (ranked #{rank}); asked to explain, it said: "
    "\"{rationale}\"\n"
    "Independent fact-check confirming Image2 does satisfy the instruction: {fact}")

RULE_ASK = (
    "Task: In this case the verifier gave a low score to the image that actually is the correct target of "
    "the instruction. First, silently pin down the specific type of situation that misled the verifier here "
    "— the particular kind of instruction, or the particular way the stated condition is met, that it "
    "mishandled. Then induce exactly one short consideration that speaks to that type of situation and would "
    "help the verifier judge cases of that type correctly. Write it as one simple, plainly-worded "
    "declarative sentence: general in wording — do not name any specific object, color, scene, animal, "
    "clothing, material, count, or proper noun — yet tied to that type of situation rather than stated as "
    "the broadest possible generality about instructions versus similarity. Phrase it as a conditional "
    "statement whose opening clause names the type of situation it applies to, so it reads as an allowance "
    "that holds specifically within that situation, not as a general stance. Use measured, neutral wording "
    "and avoid extreme or absolute phrasing. Output only the sentence, nothing else.")

CLEAN_ASK = (
    "Rewrite this one-sentence consideration for a composed-image-retrieval verifier so that it: "
    "(1) names no specific object, color, scene, animal, clothing, material, count, or proper noun — "
    "replace any such word with the general type of situation it exemplifies; "
    "(2) uses measured, neutral wording with no extreme or absolute phrasing (no wording that demands "
    "something must/always/never happen, and nothing that tells the verifier to be strict). "
    "Keep the underlying reasoning principle and keep it to one simple, plainly-worded declarative "
    "sentence. Change as little as possible and preserve the specific type of situation the sentence is "
    "about — do not flatten it into a broad generality. If it already satisfies both, return it exactly "
    "unchanged. Output only the final sentence.\n\nSentence: ")

TIGHTENING_CASE = (
    "\n\nOne case where the verifier misjudged. "
    "Image1 = the reference image. Instruction: \"{t_mod}\".\n"
    "Image2 = a candidate that does not satisfy this instruction. The verifier gave Image2 "
    "a high score p(yes)={p:.2f} (ranked #{rank}); asked to explain, it said: "
    "\"{rationale}\"\n"
    "Independent fact-check confirming Image2 does not satisfy the instruction: {fact}")

TIGHTEN_RULE_ASK = (
    "Task: In this case the verifier gave a high score to an image that does not satisfy the "
    "instruction. First, silently pin down the specific type of situation that misled the verifier "
    "here — the particular kind of instruction, or the particular way the stated condition fails "
    "to be met, that it mishandled. Then induce exactly one short consideration that speaks to that "
    "type of situation and would help the verifier judge cases of that type correctly. Write it as "
    "one simple, plainly-worded declarative sentence: general in wording — do not name any specific "
    "object, color, scene, animal, clothing, material, count, or proper noun — yet tied to that type "
    "of situation rather than stated as the broadest possible generality about instructions versus "
    "similarity. Phrase it as a conditional statement whose opening clause names the type of situation "
    "it applies to, so it reads as a requirement that applies specifically within that situation, not "
    "as a general stance. Judge the candidate on its own against the instruction; do not compare it to "
    "any other candidate and use no ranking language. Use measured, neutral wording and avoid extreme "
    "or absolute phrasing. Output only the sentence, nothing else.")

TIGHTEN_CLEAN_ASK = (
    "Rewrite this one-sentence consideration for a composed-image-retrieval verifier so that it: "
    "(1) names no specific object, color, scene, animal, clothing, material, count, or proper noun — "
    "replace any such word with the general type of situation it exemplifies; "
    "(2) uses measured, neutral wording with no extreme or absolute phrasing (no always/never, and no "
    "blanket demand that applies outside the situation named in its opening clause); "
    "(3) judges a single candidate against the instruction on its own — no comparison to another "
    "candidate and no ranking language. "
    "Keep the underlying reasoning principle and keep it to one simple, plainly-worded declarative "
    "sentence. Change as little as possible and preserve the specific type of situation the sentence is "
    "about — do not flatten it into a broad generality. If it already satisfies all three, return it "
    "exactly unchanged. Output only the final sentence.\n\nSentence: ")

GROUPING = (
    "Below are {n} short corrective considerations, each induced from one failure of a frozen "
    "yes/no verifier for composed image retrieval. Cluster considerations that express the same "
    "verifier decision principle and would guide the same kind of judgement for the same reason. "
    "Differences in wording or in the concrete example do not require separate groups. Keep "
    "considerations separate when their validity depends on materially different triggering "
    "conditions, visual evidence, or judgement direction. Do not prefer either more groups or "
    "fewer groups. For each group, write one simple, neutral representative sentence that "
    "preserves the shared condition and reasoning of its members without adding unsupported "
    "advice. Name no specific object, color, scene, animal, clothing, material, count, or proper "
    "noun.\nReturn only a JSON array, each element "
    '{{"rule": <representative sentence>, "members": [<source numbers>]}}, '
    "sorted by decreasing number of members. Every source number must appear exactly once across "
    "all member lists. No prose outside the JSON.")

GROUPING_REPAIR = (
    "A clustering response accidentally omitted the source rules listed below. Assign every omitted "
    "source to an existing cluster only when it expresses the same verifier decision principle and would "
    "guide the same kind of judgement for the same underlying reason. Otherwise assign "
    "it to a new group labelled N01, N02, and so on. Different omitted sources may share one new-group "
    "label only when they express the same decision principle. Do not prefer either merging or splitting.\n\n"
    "Return only a JSON array with exactly one element per omitted source in source-number order: "
    "{{\"source\": <number>, \"assignment\": \"C01 or N01\", \"reason\": \"short neutral reason\"}}.\n\n"
    "Existing clusters:\n"
    "{clusters}"
    "\n\nOmitted source rules:\n"
    "{missing}")

GROUPING_AUDIT = (
    "Audit each proposed cluster of corrective verifier rules independently. Do not prefer either "
    "more clusters or fewer clusters. Keep a cluster together when all members would guide the same kind "
    "of verifier judgement for the same underlying reason. Differences in wording, concrete examples, or "
    "closely related manifestations do not require a split. Split only when validity depends on materially "
    "different triggering conditions, visual evidence, or judgement direction.\n\n"
    "For every cluster return decision=keep when it is one coherent decision principle. Otherwise return "
    "decision=split and partition its source numbers into the smallest coherent groups supported by the "
    "input. Every source number must appear exactly once within its original cluster. Return only a JSON "
    "array in cluster order with elements {{\"cluster_id\":\"C01\",\"decision\":\"keep|split\","
    "\"groups\":[[source numbers],...],\"reason\":\"short neutral reason\"}}. For keep, groups must "
    "contain the original member list as one group.\n\n"
    "Module: {module}\n\n{blocks}")

GROUP_NAMING = (
    "The memberships of the following verifier-rule clusters are frozen and must not be changed. For "
    "each cluster write one simple, neutral coherent decision principle that preserves the shared triggering "
    "condition and judgement basis of all its members without adding unsupported advice. For a singleton, "
    "cleanly retain its meaning. Name no specific object, color, scene, animal, clothing, material, count, "
    "or proper noun. Return only a JSON array in order with elements "
    "{{\"cluster_id\":\"C01\",\"rule\":\"...\"}}.\n\n"
    "Module: {module}\n\n{blocks}")

VERIFIER_PLAN = (
    "Task: given a reference image and a short edit instruction, a yes/no verifier looks at the reference "
    "image, the instruction, and one candidate image, and gives one score p(yes) that the candidate is the "
    "intended target (the reference with the instruction applied). Candidates are ranked by this score.\n\n"
    "The verifier should honour all of the following learned rules:\n{body}\n\n"
    "Write one ordered procedure the verifier runs every time it reads (reference image + instruction + one "
    "candidate) to reach its judgement, so that the rules above are naturally honoured.\n"
    "Each step = one concrete thing to look at or compare, using only the reference image, the instruction, "
    "and the candidate.\n"
    "Describe the steps in order (what to look at first, next, and so on).\n"
    "The last step weighs what was observed and reaches the judgement.\n"
    "Name no specific object, colour, scene, animal, clothing, material, count, or proper noun; use plain "
    "measured wording.\n"
    "Output only the numbered steps 'step 1: ... / step 2: ...' (3-5 steps), nothing else.")
