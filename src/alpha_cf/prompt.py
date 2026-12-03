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

PROMPT_REASONING = """
Consult the node tags and propose up to five untested local edits to the original parent.
Copy a supplied path. For a feature swap, change one market input. For a window or
operator change, keep all other arguments fixed. For a structure edit, change a binary
combiner or its input order. For a subtree edit, prune to one input, wrap the target,
or rewrite one proper subtree. Return JSON with a mechanisms list. Each item has path,
kind (feature, operator, window, structure or subtree), replacement and a short claim.

Parent: {parent}
AST nodes and prior tags: {nodes}
Expression limits: {limits}
"""

PROMPT_EVOLUTION = """
Diagnose each measured edit and use the diagnoses to propose up to five offspring.
PN measures the fraction of the parent's winning days lost; PS measures the fraction
of its losing days recovered. High PN / low PS indicates a core to preserve; low / low
suggests redundant structure to prune; low / high suggests a suboptimal component to
replace; high / high suggests complementary regimes worth branching into. Null means
the conditioning set is empty. If given only metric differences, reason from those
differences. If given only parent metrics, propose revisions directly from them.

Return JSON with roles (an object mapping each current edit ID to core, redundant,
suboptimal or complementary) and offspring (a list). For each offspring give expression,
provenance (refinement or complementary), a short description and evidence_refs (current
edit IDs, or [] for an exploratory proposal). When no edits are supplied, use empty roles.

Parent: {parent}
Prior node tags: {tags}
Training evidence: {evidence}
Expression limits: {limits}
"""
