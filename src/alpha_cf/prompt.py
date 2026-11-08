"""Task templates following utils.prompt; operator meanings follow alphagen."""
from utils.prompt import PROMPT_HEAD

PROMPT_FEATURES_AND_OPERATORS = """
The available features and operators are listed below. Use functional notation exactly.
Features: $open/$high/$low/$close are daily prices; $vwap is volume-weighted average
price; $volume is traded volume. Prefer returns, ratios or ranks when combining scales.
Scalars are decimals (0.0, 1.0, 0.000001); windows/lags are concrete integers, not %d.
Do not use scientific notation, Python/infix syntax, placeholders or unnamed operators.

Unary: Abs(x), Log(x), SLog1p(x)=sign(x)*log(1+abs(x)), Inv(x)=1/x,
Sign(x), Rank(x)=ascending cross-sectional rank.
Binary: Add(x,y), Sub(x,y), Mul(x,y), Div(x,y), Pow(x,y).
GetGreater(x,y)=elementwise maximum; GetLess(x,y)=elementwise minimum.
Greater/Less are aliases for maximum/minimum, NOT Boolean comparisons.
Ref(x,d)=x[t-d], d>=0. TsDelta(x,d)=x[t]-x[t-d], d>=1.
Other rolling operators require d>=2:
TsMean/TsSum/TsStd/TsVar(x,d): rolling mean/sum/sample standard deviation/sample variance.
TsMin/TsMax/TsMed(x,d): rolling minimum/maximum/median.
TsMinMaxDiff(x,d)=max(x,d)-min(x,d); TsMaxDiff(x,d)=x-max(x,d);
TsMinDiff(x,d)=x-min(x,d); TsMad(x,d)=mean absolute deviation about the rolling mean.
TsIr(x,d)=mean(x,d)/std(x,d); TsDiv(x,d)=x/mean(x,d).
TsSkew/TsKurt(x,d): rolling skewness/excess kurtosis of the supplied input.
TsRank(x,d): descending time-series rank; a unique maximum has rank 1/d, minimum 1.
TsPctChange(x,d): last/first-1 over the d observations.
TsWMA(x,d): linearly weighted rolling mean; TsEMA(x,d): exponentially weighted mean.
TsCov/TsCorr(x,y,d): rolling covariance/correlation of two series.
Keep log inputs positive and denominators meaningful. Constants are not standalone alphas.
Nested windows consume cumulative history; respect the supplied expression limits.
Example: Div(Sub($close,$open),Add(Sub($high,$low),0.000001)).

Evaluation: R is the signed daily cross-sectional RankIC of a formula with future returns.
Standalone quality is |R|; a negative R is not worse merely because of its sign.
Pool contribution is how much the pool's linear combination of factors gains from a factor;
the combination may give any factor a negative weight.
For each measured mechanism edit you receive:
delta_ic: change in standalone quality |R| from the parent to the edited formula.
delta_pool: change in pool contribution when the edited formula replaces the parent.
distance: how much the stock ranking changes, from 0 (the same ranking, possibly reversed)
to 1 (an unrelated ranking).
coverage_change: share of stock-days that gain or lose a valid value.
common_rank_correlation: rank correlation of the two formulas on stock-days both cover.
prediction_error: for each component, whether your predicted direction disagreed with the
measured one; changes too small to matter count as flat.
Positive shifts and scales such as Add(f,0.0001) or Mul(f,1.0) leave rankings unchanged,
but an epsilon inside a denominator can change which stocks have valid values.
A null value means unmeasured, not zero. Measurements hold for the exact parent, edit and
pool; they are not guarantees for transferred or modified mechanisms.
"""

PROMPT_REASONING = """
Perform counterfactual reasoning about this factor's structural mechanisms.
Identify structural mechanisms with coherent financial or mathematical meanings.
A mechanism may span multiple operators; mechanisms may be nested or overlap.
Explain your understanding in at most 3 short sentences: what the complete formula
computes, a tentative economic hypothesis, and important validity conditions or unknowns.
Previous understanding may describe an ancestor; reassess it against the current formula.
Propose informative counterfactuals that distinguish competing explanations of the factor.
For each mechanism, state in claim the hypothesis being tested, and commit in prediction to the
direction of each effect before any measurement: delta_ic and delta_pool are each up, flat or down,
and distance is flat or up, stating whether the stock ranking changes materially.
A contradiction should help revise the hypothesis.
These are predictions, not measurements; do not invent scores or prescribe evolution decisions.

Choose the number of mechanisms based on factor complexity, at most 5; do not pad the list.
Inspect the whole factor for redundant structure, and consider both simplifications
and quality improvements. Finding redundancy does not prevent proposing improvements.
Examples: Add(f,0.0001) -> f, Mul(Div(f,2.0),2.0) -> f, Mul(f,1.0) -> f.
Check the effect in the full expression: an internal shift may change a nonlinear
parent operator, and dropping Log or a denominator guard may change validity.
Also explore quality improvements through windows, inputs or economic hypotheses. Explain what each comparison tests.
Copy a path from the supplied AST: root [], unary/rolling input [0], binary inputs [0]/[1].
To change a window, replace its rolling subtree with the revised expression.
For a whole-factor rewrite, use root []. Each edit starts from the original parent.
Only the selected subtree is replaced; the resulting whole factor must remain executable,
nonconstant and within the expression limits. An unchanged formula is not an intervention.
You may probe algebraic redundancy: for Mul(1.0,$close), path [] and replacement "$close"
test whether the multiplication contributes anything. Do not exclude such edits.
If no useful edit exists, return an empty mechanisms list. When measurement is disabled,
still propose edits, but no evidence will be measured. Check syntax and paths yourself.

Given parent: {parent}
Signed RankIC: {reward}
Pool contribution: {pool_contribution}
Previous understanding: {previous_understanding}
AST: {nodes}
Measurement enabled: {cf_enabled}
Expression limits: {limits}

Return only {{"understanding":"Up to 3 short sentences",
"mechanisms":[{{"path":[],"description":"...","replacement":"...",
"claim":"Hypothesis being tested",
"prediction":{{"delta_ic":"up|flat|down","delta_pool":"up|flat|down","distance":"flat|up"}}}}]}}.
"""

# Level-2 ablation: interventions with observed outcomes, but no understanding or predictions.
PROMPT_FEATURES_AND_OPERATORS_OBSERVED = PROMPT_FEATURES_AND_OPERATORS.replace(
    "prediction_error: for each component, whether your predicted direction disagreed with the\n"
    "measured one; changes too small to matter count as flat.\n", "")
assert PROMPT_FEATURES_AND_OPERATORS_OBSERVED != PROMPT_FEATURES_AND_OPERATORS

PROMPT_INTERVENTION = """
Propose interventions on this factor's structural mechanisms.
Identify structural mechanisms with coherent financial or mathematical meanings.
A mechanism may span multiple operators; mechanisms may be nested or overlap.
Each intervention will be executed, and its measured effects will be returned to you before
you generate children. Do not state hypotheses or predict effects; do not invent scores or
prescribe evolution decisions.

Choose the number of mechanisms based on factor complexity, at most 5; do not pad the list.
Inspect the whole factor for redundant structure, and consider both simplifications
and quality improvements. Finding redundancy does not prevent proposing improvements.
Examples: Add(f,0.0001) -> f, Mul(Div(f,2.0),2.0) -> f, Mul(f,1.0) -> f.
Check the effect in the full expression: an internal shift may change a nonlinear
parent operator, and dropping Log or a denominator guard may change validity.
Also explore quality improvements through windows, inputs or economic hypotheses.
Copy a path from the supplied AST: root [], unary/rolling input [0], binary inputs [0]/[1].
To change a window, replace its rolling subtree with the revised expression.
For a whole-factor rewrite, use root []. Each edit starts from the original parent.
Only the selected subtree is replaced; the resulting whole factor must remain executable,
nonconstant and within the expression limits. An unchanged formula is not an intervention.
You may probe algebraic redundancy: for Mul(1.0,$close), path [] and replacement "$close"
test whether the multiplication contributes anything. Do not exclude such edits.
If no useful edit exists, return an empty mechanisms list. Check syntax and paths yourself.

Given parent: {parent}
Signed RankIC: {reward}
Pool contribution: {pool_contribution}
AST: {nodes}
Measurement enabled: {cf_enabled}
Expression limits: {limits}

Return only {{"mechanisms":[{{"path":[],"description":"...","replacement":"..."}}]}}.
"""

PROMPT_EVOLUTION_OBSERVED = """
Generate children from the measured effects of this parent's mechanism interventions,
citing current mechanism IDs (m1, m2, ...). Distinguish changed common ranks from changed
coverage.

Choose how many complete new child factors to generate, from 0 to 5, based on the
number and scope of this parent's mechanisms and the factor's complexity. Do not pad
proposals to reach a quota. If no worthwhile improvement is justified, return an empty
offspring list; the parent will be retained.
First look for redundant structure using the measured mechanisms and historical evidence.
Propose simpler equivalent children where useful, e.g. Add(f,0.0001),
Mul(Div(f,2.0),2.0), Mul(f,1.0) -> f. Simplification and quality improvement compete together;
you may also explore windows, inputs, whole economic hypotheses or composed structures
when redundancy exists.
Check near-equivalence in the complete factor, not merely a subtree.
Use delta_ic, delta_pool and distance together. Near-zero distance can
justify eliminating redundant structure. Conflicting evidence is a tradeoff to reason
about, not a predetermined decision. Unmeasured evidence is not zero.
Mechanism evidence and memory are context for your reasoning, not automatic replacement
candidates. You decide whether to reproduce a measured edit or propose a new structure.
Negative delta_ic is useful evidence that this intervention hurt standalone quality;
do not discard negative evidence or mistake every intervention for an improvement.
Historical memory contains ALL previous evolutions of this seed's independent chain:
ancestor factors, intervention evidence, offspring proposals and selection/retention outcomes.
Use both successful and rejected attempts. An empty history means this chain has not
evolved before, unless memory is disabled. Historical credits belong to their original
factor and pool context; do not assume they carry unchanged to the current parent.

{selection_policy}

For each child, return its final expression, evidence_refs listing current mechanism IDs,
and a brief description (1-2 sentences) of the change and the measured evidence it uses.
References may include useful negative evidence.
Use [] for exploration without a direct current mechanism reference, and say it is exploratory.
Historical evidence can inform the description but must not be cited as a current mechanism ID.
Do not treat a positive parent intervention credit as proof that a composed child will work.
Reference actual supplied measurements.
Do not invent measurements or prescribe an operation category. Check syntax,
dimensional meaning, denominators and expression
limits. Avoid exact duplicates of the current pool or previously generated children.
Existing measured evidence need not transfer unchanged to a new context, so all children
will be evaluated.

Parent and evidence: {parent}
This factor chain's complete past evolution history: {historical_memory}
Existing expressions: {existing_expressions}
Expression limits: {limits}

Return only {{"offspring":[{{"expression":"...","evidence_refs":["m1"],
"description":"Change and the measured evidence it uses"}}]}}.
Allow 0 to 5 children. All text fields must be nonempty strings; evidence_refs must be a list
of current IDs or [].
"""

SELECTION_SCORED = """
Each child then competes with the parent for its slot in the pool on the training split,
judged by standalone predictive quality, added contribution to the pool, diversity from
the other factors and signal stability. These scores are not returned to you, so propose
children because the evidence supports them, not to chase a score.
"""

SELECTION_RANDOM = """
One valid new child is drawn uniformly at random to replace its parent; children are not
scored before the draw. If the drawn child is unusable or no valid new child exists, the
parent is retained.
"""

PROMPT_EVOLUTION = """
First return updated_understanding in at most 3 short sentences. Compare the initial understanding and counterfactual
predictions with measured evidence and the prediction errors supplied for each component,
citing current mechanism IDs (m1, m2, ...). Explain what was supported or contradicted, which structures serve which roles, and
what remains uncertain. Distinguish changed common ranks from changed coverage; economic
stories are hypotheses, not causal proofs. With no measured evidence, explicitly retain
uncertainty rather than claim confirmation. Revise historical beliefs when current evidence conflicts.

Choose how many complete new child factors to generate, from 0 to 5, based on the
number and scope of this parent's mechanisms and the factor's complexity. Do not pad
proposals to reach a quota. If no worthwhile improvement is justified, return an empty
offspring list; the parent will be retained.
First look for redundant structure using the measured mechanisms and historical evidence.
Propose simpler equivalent children where useful, e.g. Add(f,0.0001),
Mul(Div(f,2.0),2.0), Mul(f,1.0) -> f. Simplification and quality improvement compete together;
you may also explore windows, inputs, whole economic hypotheses or composed structures
when redundancy exists.
Check near-equivalence in the complete factor, not merely a subtree.
Use delta_ic, delta_pool and distance together. Near-zero distance can
justify eliminating redundant structure. Conflicting evidence is a tradeoff to reason
about, not a predetermined decision. Unmeasured evidence is not zero.
Mechanism evidence and memory are context for your reasoning, not automatic replacement
candidates. You decide whether to reproduce a measured edit or propose a new structure.
Negative delta_ic is useful evidence that this intervention hurt standalone quality;
do not discard negative evidence or mistake every counterfactual edit for an improvement.
Historical memory contains ALL previous evolutions of this seed's independent chain:
ancestor factors, counterfactual evidence, offspring proposals and selection/retention outcomes.
Use both successful and rejected attempts. An empty history means this chain has not
evolved before, unless memory is disabled. Historical credits belong to their original
factor and pool context; do not assume they carry unchanged to the current parent.

{selection_policy}

For each child, return its final expression, evidence_refs listing current mechanism IDs,
and a brief description (1-2 sentences): connect the updated understanding to the change
and state the new hypothesis being tested. References may include useful negative evidence.
Use [] for exploration without a direct current mechanism reference, and say it is exploratory.
Historical evidence can inform the description but must not be cited as a current mechanism ID.
Do not treat a positive parent intervention credit as proof that a composed child will work;
the new formula is still an untested hypothesis. Reference actual supplied measurements.
Do not invent measurements or prescribe an operation category. Check syntax,
dimensional meaning, denominators and expression
limits. Avoid exact duplicates of the current pool or previously generated children.
Existing measured evidence need not transfer unchanged to a new context, so all children
will be evaluated.

Parent and evidence: {parent}
This factor chain's complete past evolution history: {historical_memory}
Existing expressions: {existing_expressions}
Expression limits: {limits}

Return only {{"updated_understanding":"Up to 3 short sentences grounded in evidence",
"offspring":[{{"expression":"...","evidence_refs":["m1"],
"description":"Understanding used, change and hypothesis to test"}}]}}.
Allow 0 to 5 children; even with offspring=[], return updated_understanding.
All text fields must be nonempty strings; evidence_refs must be a list of current IDs or [].
"""

# The no-feedback ablation shares all unchanged generation instructions with Full.
# Only evidence/revision clauses and the revised-understanding output are replaced.
PROMPT_EVOLUTION_UNREVISED = PROMPT_EVOLUTION
for _old, _new in (
    (PROMPT_EVOLUTION.split("\n\n", 1)[0],
     "\nUse the initial understanding to generate offspring. Intervention measurements are\n"
     "not supplied. Do not revise the understanding or claim that a hypothesis was tested."),
    ("First look for redundant structure using the measured mechanisms and historical evidence.",
     "First look for redundant structure using proposed mechanisms and historical attempts."),
    ("Use delta_ic, delta_pool and distance together. Near-zero distance can\n"
     "justify eliminating redundant structure. Conflicting evidence is a tradeoff to reason\n"
     "about, not a predetermined decision. Unmeasured evidence is not zero.",
     "Treat mechanism claims and predictions as untested hypotheses. Unmeasured values are not zero."),
    ("Mechanism evidence and memory are context for your reasoning, not automatic replacement\n"
     "candidates. You decide whether to reproduce a measured edit or propose a new structure.",
     "Mechanism proposals and memory are context for generation, not automatic replacement\n"
     "candidates. You decide whether to reproduce a proposed edit or propose a new structure."),
    ("Negative delta_ic is useful evidence that this intervention hurt standalone quality;\n"
     "do not discard negative evidence or mistake every counterfactual edit for an improvement.\n", ""),
    ("ancestor factors, counterfactual evidence, offspring proposals and selection/retention outcomes.",
     "ancestor factors, initial understandings, untested mechanism proposals and selection/retention outcomes."),
    ("evolved before, unless memory is disabled. Historical credits belong to their original\n"
     "factor and pool context; do not assume they carry unchanged to the current parent.",
     "evolved before, unless memory is disabled. Historical hypotheses remain untested."),
    ("connect the updated understanding to the change", "connect the initial understanding to the change"),
    ("References may include useful negative evidence.", "References identify proposals, not measured support."),
    ("Historical evidence can inform the description", "Historical proposals can inform the description"),
    ("Do not treat a positive parent intervention credit as proof that a composed child will work;\n"
     "the new formula is still an untested hypothesis. Reference actual supplied measurements.",
     "A proposed edit does not prove that a composed child will work. Do not claim measured support."),
    ("Existing measured evidence need not transfer unchanged to a new context, so all children\n"
     "will be evaluated.", "All children will be evaluated."),
    ("Parent and evidence: {parent}", "Parent and proposed mechanisms: {parent}"),
    ('Return only {{"updated_understanding":"Up to 3 short sentences grounded in evidence",\n"offspring":',
     'Return only {{"offspring":'),
    ("Allow 0 to 5 children; even with offspring=[], return updated_understanding.",
     "Allow 0 to 5 children. Do not return updated_understanding."),
):
    assert _old in PROMPT_EVOLUTION_UNREVISED, _old
    PROMPT_EVOLUTION_UNREVISED = PROMPT_EVOLUTION_UNREVISED.replace(_old, _new)
del _old, _new
