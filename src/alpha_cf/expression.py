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
        return replacement
    result = deepcopy(expr)
    parent = at(result, path[:-1])
    setattr(parent, children(parent)[path[-1]], replacement)
    return result


def validate(expr, args):
    nodes = list(walk(expr))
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
    new_inputs = [str(getattr(baseline, k)) for k in children(baseline)]
    same_window = getattr(node, "_delta_time", None) == getattr(baseline, "_delta_time", None)
    kind = mechanism["kind"]
    allowed = {
        "feature": isinstance(node, E.Feature) and isinstance(baseline, E.Feature),
        "window": type(node) is type(baseline) and inputs == new_inputs and not same_window,
        "operator": (isinstance(node, E.Operator) and isinstance(baseline, node.category_type())
                     and type(node) is not type(baseline) and inputs == new_inputs and same_window),
        "structure": (isinstance(node, E.BinaryOperator) and isinstance(baseline, E.BinaryOperator)
                      and sorted(inputs) == sorted(new_inputs)),
        "subtree": (str(baseline) in inputs or str(node) in new_inputs
                    or (bool(path) and bool(inputs) and baseline.is_featured)),
    }
    if not allowed.get(kind) or str(node) == str(baseline):
        raise ValueError(f"Invalid {kind} edit at {path}")
    return validate(replace(expr, path, baseline), args)


def inherit_tags(parent, child, origin):
    """Carry tags on unchanged subtrees, including branches moved by a prune or wrap."""
    sources = {}
    for path, node in walk(parent):
        sources.setdefault(str(node), {})[path] = node

    targets = dict(walk(child))
    used = set()

    def visit(path, node):
        matches = sources.get(str(node), {})
        source = matches.get(path)
        if source is None and len(matches) == 1:
            old_path, moved = next(iter(matches.items()))
            if str(targets.get(old_path)) != str(moved):
                source = moved
        if source is not None and source not in used:
            for (_, old), (_, new) in zip(walk(source), walk(node)):
                new.causal_tag = (deepcopy(getattr(old, "causal_tag", {"role": "pending"}))
                                  if old not in used else dict(role="pending", origin=origin))
                used.add(old)
        else:
            node.causal_tag = dict(role="pending", origin=origin)
            for i, name in enumerate(children(node)):
                visit(path + (i,), getattr(node, name))

    visit((), child)
