"""Small AST helpers; execution and parsing belong to alphagen."""
from copy import deepcopy
from decimal import Decimal
import re

from alphagen.data import expression as E
from alphagen.data.tree import ExpressionBuilder, ExpressionParser


class FormulaBuilder(ExpressionBuilder):
    # Text formulas may push constants from different nesting levels consecutively.
    validate_const = ExpressionBuilder.validate_feature


def children(expr):
    if isinstance(expr, (E.UnaryOperator, E.RollingOperator)):
        return ("_operand",)
    if isinstance(expr, (E.BinaryOperator, E.PairRollingOperator)):
        return ("_lhs", "_rhs")
    return ()


def walk(expr, path=()):
    yield path, expr
    for i, name in enumerate(children(expr)):
        yield from walk(getattr(expr, name), path + (i,))


def at(expr, path):
    for i in path:
        if type(i) is not int or i < 0 or i >= len(children(expr)):
            raise ValueError(f"Invalid subtree path: {path}")
        expr = getattr(expr, children(expr)[i])
    return expr


def replace(expr, path, replacement):
    if not path:
        return deepcopy(replacement)
    result = deepcopy(expr)
    parent = at(result, path[:-1])
    at(parent, path[-1:])
    setattr(parent, children(parent)[path[-1]], deepcopy(replacement))
    return result


def body_nodes(expr):
    # A single outer sign flip does not increase the factor body complexity.
    body = expr._rhs if (isinstance(expr, E.Sub) and isinstance(expr._lhs, E.Constant)
                        and expr._lhs._value == 0.0) else expr
    return list(walk(body))


def complexity(expr):
    return len(body_nodes(expr))


def validate(expr, args):
    nodes = body_nodes(expr)
    if not expr.is_featured or len(nodes) > args.max_nodes or max(len(p) for p, _ in nodes) >= args.max_depth:
        raise ValueError("Expression has no feature or exceeds size/depth limits")

    def lookback(node):
        days = max((lookback(getattr(node, name)) for name in children(node)), default=0)
        if hasattr(node, "_delta_time"):
            w = node._delta_time
            minimum = 0 if isinstance(node, E.Ref) else 1 if isinstance(node, E.TsDelta) else 2
            if w < minimum:
                raise ValueError("Illegal window or future reference")
            days += w if isinstance(node, (E.Ref, E.TsDelta)) else w - 1
        return days
    if lookback(expr) > args.max_backtrack:
        raise ValueError("Expression exceeds available history")
    return expr


def parse(text, args, featured=True):
    def canonical(source):
        source = re.sub(r"\s+", "", source)
        source = re.sub(r"\b(Greater|Less)(?=\()", r"Get\1", source)
        return re.sub(r"-?\d+(?:\.\d*)?[eE][+-]?\d+",
                      lambda m: format(Decimal(m[0]), "f"), source)
    text = canonical(text)
    builder = FormulaBuilder()
    for token in ExpressionParser().tokenize(text):
        builder.add_token(token)
    expr = builder.get_tree()
    if canonical(str(expr)) != text:
        raise ValueError("Malformed expression arguments")
    return validate(expr, args) if featured else expr


def ablate(expr, mechanism, args):
    path = mechanism["path"]
    if not isinstance(path, list):
        raise ValueError("An edit path must be a list of child indices")
    node = at(expr, path)
    baseline = parse(mechanism["replacement"], args, featured=False)
    inputs = [str(getattr(node, k)) for k in children(node)]
    other_inputs = [str(getattr(baseline, k)) for k in children(baseline)]
    feature_edit = isinstance(node, E.Feature) and isinstance(baseline, E.Feature)
    window_edit = type(node) is type(baseline) and hasattr(node, "_delta_time")
    operator_edit = (type(node) is not type(baseline) and inputs and
                     getattr(node, "_delta_time", None) == getattr(baseline, "_delta_time", None))
    if not (str(baseline) in inputs or feature_edit or
            (inputs == other_inputs and (window_edit or operator_edit))):
        raise ValueError("Remove one operator or change one feature, window or operator")
    result = validate(replace(expr, path, baseline), args)
    if str(result) == str(expr):
        raise ValueError("Unchanged intervention")
    return result
