"""Counterfactual reasoning -> mechanism memory -> evolution -> pool update."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import json
import os
import random
import re
import time

import torch
import httpx
from openai import APIConnectionError, APIError, APIStatusError, OpenAI
from .expression import ablate, complexity, parse, walk
from .alpha_pool import spearman
from .prompt import PROMPT_HEAD, PROMPT_FEATURES_AND_OPERATORS, PROMPT_REASONING, PROMPT_INTERVENTION, PROMPT_EVOLUTION


class LLMUnavailable(RuntimeError):
    """API or response-validation failures exhausted the configured attempts."""


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def faithfulness(rows):
    """Mean Spearman agreement over the two committed rankings; undefined audits stay null."""
    axes = ("pn", "ps")
    if len(rows) < 2 or any(row.get(axis) is None or axis + "_rank" not in row
                            for row in rows for axis in axes):
        return None
    predicted = torch.tensor([[r[axis + "_rank"] for r in rows] for axis in axes], dtype=torch.float64)
    observed = torch.tensor([[r[axis] for r in rows] for axis in axes], dtype=torch.float64)
    score = spearman(predicted, observed).mean()
    return score.item() if score.isfinite() else None


def parse_reply(text, prompt, parent):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        response = json.loads(text)
    except json.JSONDecodeError:
        block = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
        if not block:
            raise
        response = json.loads(block[1])
    edits = prompt != PROMPT_EVOLUTION
    key = "mechanisms" if edits else "offspring"
    rows = response.get(key) if isinstance(response, dict) else None
    if not isinstance(rows, list) or len(rows) > 5:
        raise ValueError(f"Expected up to five {key}")
    fields = ("replacement", "claim") if edits else ("expression", "description")
    edit_ids = set() if edits else {row["id"] for row in parent["mechanisms"]}
    for row in rows:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip() for k in fields):
            raise ValueError(f"Each entry needs nonempty {fields}")
        if edits:
            path = row.get("path")
            if not isinstance(path, list) or any(type(i) is not int or i < 0 for i in path):
                raise ValueError("An edit path must be a list of child indices")
            if prompt == PROMPT_INTERVENTION and ("pn_rank" in row or "ps_rank" in row):
                raise ValueError("Omit rankings for the no-commit ablation")
        else:
            refs = row.get("evidence_refs")
            if not isinstance(refs, list) or not all(isinstance(r, str) and r in edit_ids for r in refs):
                raise ValueError("evidence_refs must contain only current edit IDs")
    if prompt == PROMPT_REASONING:
        for key in ("pn_rank", "ps_rank"):
            ranks = [row.get(key) for row in rows]
            if not all(type(r) is int for r in ranks) or sorted(ranks) != list(range(1, len(rows) + 1)):
                raise ValueError(f"{key} must rank the edits from 1 (lowest) to {len(rows)}")
    return response


class AlphaCFTrainer:
    def __init__(self, pool, args, log_dir):
        self.pool, self.args, self.log_dir = pool, args, log_dir
        self.memory, self.visits = {}, Counter()
        self.lineage, self.factor_ids, self.chain_ids = [], {}, {}
        self.next_factor_id = 0
        self.client = self.model = None
        if args.rounds:
            self.client = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], timeout=args.llm_timeout, max_retries=0)
            self.model = os.environ["OPENAI_MODEL_NAME"]
        self.limits = dict(nodes=args.max_nodes, depth=args.max_depth, lookback=args.max_backtrack)
        self.step = 0
        self.log_lock = Lock()

    def record(self, event, **values):
        with self.log_lock, (self.log_dir / f"round_{self.step}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(dict(event=event, **values), ensure_ascii=False, allow_nan=False) + "\n")

    def ask(self, prompt, context):
        reasoning = prompt in (PROMPT_REASONING, PROMPT_INTERVENTION)
        base_prompt = PROMPT_FEATURES_AND_OPERATORS + prompt.format(
            **{key: json.dumps(value, ensure_ascii=False) for key, value in context.items()})
        factor = context["parent"]
        log_context = dict(task="reasoning" if reasoning else "evolution",
                           factor=factor if isinstance(factor, str) else factor["expression"])
        error = ""
        attempts = self.args.llm_attempts
        for attempt in range(1, attempts + 1):
            user_prompt = base_prompt + (f"\nPrevious response failed validation: {error}\n"
                "Correct that error. Return only a valid JSON object matching the required schema, "
                "without control characters or thinking text." if error else "")
            timeout = self.args.llm_timeout * min(attempt, 2)
            max_tokens = self.args.llm_max_tokens
            self.record("llm_request", attempt=attempt, **log_context, started_at=time.time(),
                        timeout_seconds=timeout, max_tokens=max_tokens, prompt_chars=len(PROMPT_HEAD) + len(user_prompt),
                        system_prompt=PROMPT_HEAD, user_prompt=user_prompt)
            started = time.monotonic()
            try:
                parts, finish_reason, reasoning_chars = [], None, 0
                with self.client.chat.completions.create(model=self.model,
                    messages=[dict(role="system", content=PROMPT_HEAD), dict(role="user", content=user_prompt)],
                    temperature=self.args.temperature, top_p=1, max_tokens=max_tokens, timeout=timeout, stream=True) as stream:
                    for chunk in stream:
                        for choice in chunk.choices:
                            if choice.delta.content:
                                parts.append(choice.delta.content)
                            reasoning_chars += len(getattr(choice.delta, "reasoning_content", None) or "")
                            finish_reason = choice.finish_reason or finish_reason
                    if finish_reason is None:
                        raise APIConnectionError(message="Stream ended without a finish reason",
                                                 request=stream.response.request)
                text = "".join(parts)
            except (APIError, httpx.TransportError) as exc:
                retryable = not isinstance(exc, APIStatusError) or exc.status_code in (408, 409, 429) or exc.status_code >= 500
                label = type(exc).__name__ + (f" (HTTP {exc.status_code})" if isinstance(exc, APIStatusError) else "")
                detail = str(exc.__cause__ or exc)
                if getattr(exc, "body", None):
                    detail += ": " + json.dumps(exc.body, ensure_ascii=False, default=str)
                key = os.environ.get("OPENAI_API_KEY")
                if key:
                    detail = detail.replace(key, "[REDACTED]")
                self.record("llm_error", attempt=attempt, **log_context, error=label,
                            error_detail=detail, retryable=retryable, elapsed_seconds=time.monotonic() - started)
                print(f"  LLM request failed (attempt {attempt}/{attempts}, timeout={timeout}s): {label}: {detail}", flush=True)
                if not retryable:
                    raise RuntimeError(f"{label}: {detail}") from None
                if attempt == attempts:
                    raise LLMUnavailable(f"{label} after {attempts} attempts") from exc
                delay = min(self.args.llm_retry_wait * 2 ** (attempt - 1), 60)
                # Respect provider cooldowns, bounded to avoid an unbounded stall.
                if isinstance(exc, APIStatusError):
                    try:
                        delay = max(delay, min(float(exc.response.headers.get("retry-after", 0)), 300))
                    except ValueError:
                        pass
                delay += random.SystemRandom().uniform(0, min(delay * 0.2, 5))
                self.record("llm_retry", attempt=attempt, **log_context, wait_seconds=delay)
                print(f"  Retrying in {delay:.1f}s", flush=True)
                time.sleep(delay)
                continue
            self.record("llm_response", attempt=attempt, **log_context,
                        elapsed_seconds=time.monotonic() - started, response=text, finish_reason=finish_reason,
                        content_chars=len(text), reasoning_chars=reasoning_chars, max_tokens=max_tokens)
            try:
                if finish_reason == "length":
                    raise ValueError(f"Model reached its output token limit ({max_tokens}) before completing JSON; "
                                     "increase --llm-max-tokens")
                return parse_reply(text, prompt, context["parent"])
            except ValueError as exc:
                error = str(exc)
                self.record("invalid_llm_response", attempt=attempt, **log_context, error=error)
                print(f"  Invalid LLM response (attempt {attempt}/{attempts}): {exc}", flush=True)
                if attempt == attempts:
                    raise LLMUnavailable(f"Invalid response after {attempts} attempts: {error}") from exc

    def evaluate(self, text):
        try:
            expr = parse(text, self.args)
            result = self.pool.evaluate(expr)
            self.record("factor", expression=str(expr),
                        **{k: v for k, v in result.items() if k not in ("signal", "combination_signal", "wins")})
            print(f"> Evaluated: RankIC={result['reward']:+.6f}, |R|={abs(result['reward']):.6f}, "
                  f"cost={result['cost']:.6f}, nodes={complexity(expr)}, expr={expr}", flush=True)
            return expr
        except (ValueError, IndexError) as exc:
            self.record("invalid", expression=text, error=str(exc))
            print(f"  Skip {text}: {exc}", flush=True)
            return None

    def initialize(self, seeds):
        if len(seeds) != self.args.pool_capacity:
            raise ValueError(f"Need exactly {self.args.pool_capacity} seeds, got {len(seeds)}")
        print(f"=== Initialization: loading {len(seeds)} curated factors ===", flush=True)
        candidates = []
        for i, seed in enumerate(seeds, 1):
            print(f"> Seed #{i}/{len(seeds)}", flush=True)
            expr = self.evaluate(seed)
            if expr is None:
                raise ValueError(f"Invalid initial factor #{i}: {seed}")
            candidates.append(expr)
        self.pool.initialize(candidates)
        for expr in self.pool.exprs:
            factor_id = f"f{self.next_factor_id}"
            self.next_factor_id += 1
            self.factor_ids[str(expr)] = factor_id
            self.chain_ids[str(expr)] = factor_id
            self.memory[factor_id] = []
            self.lineage.append(dict(round=0, outcome="seed", child=str(expr), child_id=factor_id,
                                     parent=None, parent_id=None, chain_id=factor_id))
        self.save()

    def select_parents(self):
        exprs = self.pool.exprs
        count = min(self.args.parents, len(exprs))
        utility = self.pool.utility()
        contributions = [utility - self.pool.utility(exprs[:i] + exprs[i + 1:]) for i in range(len(exprs))]
        low_pool = sorted(range(len(exprs)), key=contributions.__getitem__)[:(len(exprs) + 1) // 2]
        low = random.sample(low_pool, count // 2)
        selected_indices = low + random.sample([i for i in range(len(exprs)) if i not in low], count - len(low))
        random.shuffle(selected_indices)
        selected = [exprs[i] for i in selected_indices]
        self.record("parent_selection", utility=utility, parents=[str(e) for e in selected],
                    members=[dict(expression=str(e), deletion_credit=contributions[i],
                                  source="low_contribution" if i in low else "random" if i in selected_indices else None)
                             for i, e in enumerate(exprs)])
        print(f"> Selected parents: {len(low)} low-contribution, {count - len(low)} random", flush=True)
        for expr in selected:
            self.visits[str(expr)] += 1
        return selected

    def reasoning_context(self, parent):
        metrics = self.pool.evaluate(parent)
        return dict(parent=str(parent), history=self.memory[self.chain_ids[str(parent)]],
                    scores=dict(rank_ic=metrics["reward"], win_rate=metrics["wins"].double().mean().item()),
                    nodes=[dict(path=p, expression=str(n)) for p, n in walk(parent)], limits=self.limits)

    def reason_about(self, parent, reasoning):
        proposals = reasoning["mechanisms"]
        self.record("edit_proposals", factor=str(parent), before_execution=True, mechanisms=proposals)
        evidence, seen = [], set()
        for i, proposal in enumerate(proposals, 1):
            try:
                changed = ablate(parent, proposal, self.args)
                if str(changed) in seen:
                    raise ValueError("Repeated counterfactual")
                row = dict(id=f"m{i}", factor=str(parent), path=proposal["path"],
                           replacement=proposal["replacement"], counterfactual=str(changed), claim=proposal["claim"])
                if not self.args.no_commit:
                    row.update(pn_rank=proposal["pn_rank"], ps_rank=proposal["ps_rank"])
                row.update(self.pool.edit_outcome(parent, changed))
                seen.add(str(changed))
                evidence.append(row)
                self.record("mechanism", **row)
            except (ValueError, IndexError) as exc:
                self.record("invalid_mechanism", factor=str(parent), proposal=proposal, error=str(exc))
        self.record("faithfulness", factor=str(parent), proposed=len(proposals), evaluated=sum("pn" in row for row in evidence),
                    score=faithfulness(evidence) if len(evidence) == len(proposals) else None)
        for row in evidence:
            if self.args.scalar_delta_only:
                del row["pn"], row["ps"]
            else:
                del row["delta_win_rate"]
        return dict(expression=str(parent), mechanisms=evidence)

    def shuffle_feedback(self, evidence):
        # Rotate the visible outcomes among edits with the same defined measurements.
        fields = ("delta_win_rate",) if self.args.scalar_delta_only else ("pn", "ps")
        groups = defaultdict(list)
        for _, parent in evidence:
            for row in parent["mechanisms"]:
                groups[tuple(row[key] is None for key in fields)].append(row)
        rng = random.Random(f"{self.args.seed}:{self.step}")
        for rows in groups.values():
            rng.shuffle(rows)
            outcomes = [tuple(row[key] for key in fields) for row in rows]
            for i, row in enumerate(rows):
                donor = (i + 1) % len(rows)
                values = outcomes[donor] if len(rows) > 1 else (None,) * len(fields)
                row.update(zip(fields, values))
                self.record("feedback_shuffle", factor=row["factor"], edit=row["id"],
                            source=[rows[donor]["factor"], rows[donor]["id"]] if len(rows) > 1 else None)

    def evolve(self, parent, previous_children):
        existing = [str(e) for e in self.pool.exprs] + previous_children
        factor_memory = self.memory[self.chain_ids[parent["expression"]]]
        print(f"> Evolving {self.factor_ids[parent['expression']]}: "
              f"{len(parent['mechanisms'])} mechanisms, {len(factor_memory)} past evolutions, "
              f"expr={parent['expression']}", flush=True)
        result = self.ask(PROMPT_EVOLUTION, dict(parent=parent, historical_memory=factor_memory,
                                                existing_expressions=existing, limits=self.limits))
        children, details, seen = [], {}, set(existing)
        for i, proposal in enumerate(result["offspring"], 1):
            text, description = proposal["expression"], proposal["description"].strip()
            print(f"  > Offspring #{i}/{len(result['offspring'])}: {text}\n"
                  f"    Evidence: {proposal['evidence_refs']}\n    Description: {description}", flush=True)
            self.record("proposal", parent=parent["expression"],
                        parent_id=self.factor_ids[parent["expression"]],
                        expression=text, description=description, evidence_refs=proposal["evidence_refs"])
            child = self.evaluate(text)
            if child is not None:
                reward = self.pool.evaluate(child)["reward"]
                self.record("candidate", expression=str(child), orientation=1 if reward >= 0 else -1)
            if child is not None and str(child) not in seen:
                children.append(child)
                details[str(child)] = dict(description=description, evidence_refs=proposal["evidence_refs"])
                seen.add(str(child))
            elif child is not None:
                print(f"  Skip duplicate offspring: {child}", flush=True)
        print(f"  Collected {len(children)} new offspring", flush=True)
        return children, details

    def save(self):
        payload = self.pool.to_dict()
        payload["split"] = "train"
        payload["ablation"] = self.args.ablation
        payload["search_policy"] = "alphacream_v3"
        payload["selection_policy"] = "uniform_eligible" if self.args.no_pool_selection else "scored_v3"
        payload["factor_ids"] = [self.factor_ids[str(e)] for e in self.pool.exprs]
        payload["chain_ids"] = [self.chain_ids[str(e)] for e in self.pool.exprs]
        payload["visits"] = dict(self.visits)
        save_json(self.log_dir / f"pool_{self.step}.json", payload)
        save_json(self.log_dir / "memory.json", self.memory)
        save_json(self.log_dir / "lineage.json", self.lineage)
        print(f"Round {self.step}: saved {len(self.pool.exprs)} factors, pool RankIC={payload['utility']:+.6f}", flush=True)

    def train(self, seeds):
        self.initialize(seeds)
        prompt = PROMPT_INTERVENTION if self.args.no_commit else PROMPT_REASONING
        for step in range(1, self.args.rounds + 1):
            self.step = step
            started = time.monotonic()
            parents = self.select_parents()
            print(f"=== Iteration {step}/{self.args.rounds}: {len(parents)} parents ===", flush=True)
            evidence = []
            contexts = [self.reasoning_context(parent) for parent in parents]
            with ThreadPoolExecutor(max_workers=self.args.reasoning_workers) as executor:
                requests = [executor.submit(self.ask, prompt, context) for context in contexts]
                for i, (parent, request) in enumerate(zip(parents, requests), 1):
                    print(f"[Counterfactual reasoning {i}/{len(parents)}]", flush=True)
                    try:
                        reasoning = request.result()
                    except LLMUnavailable as exc:
                        self.record("llm_parent_skipped", task="reasoning", factor=str(parent), error=str(exc))
                        print(f"  Skip parent reasoning; retained {parent}: {exc}", flush=True)
                        continue
                    evidence.append((parent, self.reason_about(parent, reasoning)))
                    self.pool.keep(self.pool.exprs)
            if self.args.shuffled_feedback:
                self.shuffle_feedback(evidence)
            previous_children, added = [], []
            for i, (parent_expr, parent) in enumerate(evidence, 1):
                print(f"[Evolution {i}/{len(evidence)}]", flush=True)
                try:
                    children, details = self.evolve(parent, previous_children)
                except LLMUnavailable as exc:
                    self.record("llm_parent_skipped", task="evolution", factor=str(parent_expr), error=str(exc))
                    print(f"  Skip parent evolution; retained {parent_expr}: {exc}", flush=True)
                    continue
                previous_children.extend(str(child) for child in children)
                decision = self.pool.replace_parent(parent_expr, children)
                for candidate in decision["candidates"]:
                    candidate.update(details[candidate["expression"]])
                print(f"  Slot {decision['outcome']}: {decision['child'] or decision['parent']}", flush=True)
                decision["child_description"] = details.get(decision["child"], {}).get("description")
                decision["child_evidence_refs"] = details.get(decision["child"], {}).get("evidence_refs", [])
                chain_id = self.chain_ids[str(parent_expr)]
                decision.update(round=step, parent_id=self.factor_ids[str(parent_expr)], child_id=None,
                                chain_id=chain_id)
                if decision["child"] is not None:
                    child_id = f"f{self.next_factor_id}"
                    self.next_factor_id += 1
                    self.factor_ids.pop(str(parent_expr))
                    self.factor_ids[decision["child"]] = child_id
                    self.chain_ids.pop(str(parent_expr))
                    self.chain_ids[decision["child"]] = chain_id
                    decision["child_id"] = child_id
                    added.append(decision["child"])
                self.lineage.append(decision)
                # Selection scores are never returned to the LLM; memory keeps only the outcome.
                if not self.args.no_memory:
                    self.memory[chain_id].append(dict(parent=parent, round=step,
                        outcome=decision["outcome"], retained=decision["child"] or decision["parent"]))
                self.record("replacement", **decision)
                self.pool.keep(self.pool.exprs)
            self.record("update", offspring=len(previous_children), added=added, utility=self.pool.utility())
            self.save()
            print(f"  {len(previous_children)} offspring, {len(added)} parents replaced, "
                  f"{time.monotonic() - started:.1f}s", flush=True)
        return self.pool.exprs
