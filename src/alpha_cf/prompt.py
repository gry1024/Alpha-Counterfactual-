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
"""

EDIT_TASK = """
Identify up to five local edits to the parent formula. For each edit, copy its AST path,
specify the replacement subtree, and state what its effect would tell us about the parent.
Remove an operator by keeping one input, or change exactly one feature, window or operator
without changing its other arguments. Test every edit against the original parent.
A win is a day with positive cross-sectional RankIC after orienting the formula by its
own mean training RankIC. PN is the fraction of parent wins lost after the edit.
PS is the fraction of parent losses recovered. Null means the condition had no observations.

Parent: {parent}
Training RankIC and win rate: {scores}
Previous tests and outcomes in this lineage: {history}
AST paths: {nodes}
Expression limits: {limits}
"""

PROMPT_REASONING = EDIT_TASK + """
Before seeing any results, rank the proposed edits separately by expected PN and PS.
For each axis use the integers 1 through the number of edits once each; larger means
a larger expected effect. Return JSON with a mechanisms list. Each item has path,
replacement, claim, pn_rank and ps_rank. An empty list is allowed.
"""

PROMPT_INTERVENTION = EDIT_TASK + """
Return JSON with a mechanisms list. Each item has path, replacement and claim.
Give no predicted rankings. An empty list is allowed.
"""

PROMPT_EVOLUTION = """
Propose up to five offspring of the parent using the evidence below. When PN is high
and PS low, preserve the tested component. When both are low, consider pruning it.
Low PN and high PS favor the replacement; high values on both axes suggest the two
structures work on different days. Use the observed values and your earlier claims
to judge each edit. If only a win-rate change is supplied, use that aggregate evidence.
Missing measurements give no evidence about the effect.

Parent and tested edits: {parent}
Previous tests and outcomes in this lineage: {historical_memory}
Already proposed or in the pool: {existing_expressions}
Expression limits: {limits}

Return JSON with an offspring list. Each item has expression, description and
evidence_refs (current edit IDs, or [] for an exploratory proposal).
"""
