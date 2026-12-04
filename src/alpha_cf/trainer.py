"""Actor proposals and node tags; the pool owns all Critic decisions."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import json
import os
import random
import re
import time

import httpx
from openai import APIError, APIStatusError, OpenAI
from .expression import ablate, at, inherit_tags, parse, walk
from .prompt import PROMPT_HEAD, PROMPT_FEATURES_AND_OPERATORS, PROMPT_REASONING, PROMPT_EVOLUTION


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def parse_reply(text, task, evidence):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    block = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
    response = json.loads(block[1] if block else text)
    key = "mechanisms" if task == "reasoning" else "offspring"
    rows = response.get(key) if isinstance(response, dict) else None
    if not isinstance(rows, list) or len(rows) > 5 or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"Expected a list of up to five {key}")
    if task == "reasoning":
        for row in rows:
            if not isinstance(row.get("path"), list) or not all(isinstance(row.get(k), str) for k in ("kind", "replacement", "claim")):
                raise ValueError("Each edit needs path, kind, replacement and claim")
    else:
        ids = {row["id"] for row in evidence} if isinstance(evidence, list) else set()
        roles = response.get("roles", {})
        if not isinstance(roles, dict) or set(roles) != ids or any(
            role not in ("core", "redundant", "suboptimal", "complementary") for role in roles.values()
        ):
            raise ValueError("Assign one of the four roles to each current edit ID")
        for row in rows:
            refs = row.get("evidence_refs")
            if (row.get("provenance") not in ("refinement", "complementary")
                    or not isinstance(row.get("expression"), str) or not isinstance(row.get("description"), str)
                    or not isinstance(refs, list) or not all(isinstance(ref, str) and ref in ids for ref in refs)):
                raise ValueError("Each offspring needs expression, provenance, description and valid evidence_refs")
    return response


class AlphaCFTrainer:
    def __init__(self, pool, args, log_dir):
        self.pool, self.args, self.log_dir = pool, args, log_dir
        self.step, self.next_id, self.lineage = 0, 0, []
        self.use_tags = not (args.no_ast_tags or args.factor_level_scalar_only)
        self.limits = dict(nodes=args.max_nodes, depth=args.max_depth, lookback=args.max_backtrack)
        self.lock = Lock()
        if args.rounds:
            self.client = OpenAI(base_url=os.environ["OPENAI_BASE_URL"], timeout=args.llm_timeout, max_retries=0)
            self.model = os.environ["OPENAI_MODEL_NAME"]

    def record(self, event, **values):
        with self.lock, (self.log_dir / f"round_{self.step}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(dict(event=event, **values), ensure_ascii=False, allow_nan=False) + "\n")

    def ask(self, task, parent, **context):
        template = PROMPT_REASONING if task == "reasoning" else PROMPT_EVOLUTION
        user = PROMPT_FEATURES_AND_OPERATORS + template.format(parent=str(parent), limits=self.limits,
                    **{key: json.dumps(value, ensure_ascii=False) for key, value in context.items()})
        for attempt in range(1, self.args.llm_attempts + 1):
            info = dict(task=task, factor=str(parent), attempt=attempt)
            self.record("llm_request", **info, system_prompt=PROMPT_HEAD, user_prompt=user, started_at=time.time())
            started = time.monotonic()
            try:
                parts, finish, usage = [], None, None
                with self.client.chat.completions.create(model=self.model,
                        messages=[dict(role="system", content=PROMPT_HEAD), dict(role="user", content=user)],
                        temperature=self.args.temperature, max_tokens=self.args.llm_max_tokens,
                        stream=True, stream_options={"include_usage": True}) as stream:
                    for chunk in stream:
                        if chunk.usage:
                            usage = chunk.usage.model_dump()
                        for choice in chunk.choices:
                            parts.append(choice.delta.content or "")
                            finish = choice.finish_reason or finish
                text = "".join(parts)
                self.record("llm_response", **info, elapsed_seconds=time.monotonic() - started,
                            response=text, finish_reason=finish, usage=usage)
                if finish != "stop":
                    raise ValueError(f"Incomplete model response ({finish})")
                return parse_reply(text, task, context.get("evidence"))
            except (ValueError, APIError, httpx.TransportError) as exc:
                status = exc.status_code if isinstance(exc, APIStatusError) else None
                error = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__} (HTTP {status})"
                self.record("llm_error", **info, error=error)
                print(f"  {task} attempt {attempt}: {error}", flush=True)
                if status and status < 500 and status not in (408, 409, 429):
                    raise RuntimeError(error) from None
                if isinstance(exc, ValueError):
                    user += f"\nCorrect the response format: {error}."
                if attempt < self.args.llm_attempts:
                    time.sleep(min(self.args.llm_retry_wait * 2 ** (attempt - 1), 60))
        self.record("llm_parent_skipped", task=task, factor=str(parent))
        return None

    def assign_id(self, expr, parent=None):
        expr.factor_id = f"f{self.next_id}"
        self.next_id += 1
        expr.chain_id = parent.chain_id if parent is not None else expr.factor_id

    def select_parents(self):
        members = self.pool.exprs
        count = min(self.args.parents, len(members))
        full = self.pool.utility()
        loss = {expr: full - self.pool.utility(self.pool.peers(expr)) for expr in members}
        lower = sorted(members, key=loss.get)[:(len(members) + 1) // 2]
        low = random.sample(lower, count // 2)
        selected = low + random.sample([e for e in members if e not in low], count - len(low))
        random.shuffle(selected)
        self.record("parent_selection", utility=full, parents=list(map(str, selected)),
                    members=[dict(expression=str(e), deletion_credit=loss[e],
                                  source="low_contribution" if e in low else "random" if e in selected else None)
                             for e in members])
        return selected

    def nodes(self, expr):
        return [dict(path=path, expression=str(node),
                     **({"tag": getattr(node, "causal_tag", {"role": "pending"})} if self.use_tags else {}))
                for path, node in walk(expr)]

    def measure(self, parent, reply):
        evidence, seen = [], set()
        proposals = reply["mechanisms"]
        self.record("edit_proposals", factor=str(parent), mechanisms=proposals)
        for i, proposal in enumerate(proposals, 1):
            try:
                edited = ablate(parent, proposal, self.args)
                if str(edited) in seen:
                    continue
                row = dict(id=f"m{i}", **{k: proposal[k] for k in ("path", "kind", "replacement", "claim")},
                           counterfactual=str(edited), **self.pool.edit_outcome(parent, edited))
                seen.add(str(edited))
                evidence.append(row)
                self.record("mechanism", factor=str(parent), **row)
            except (ValueError, IndexError) as exc:
                self.record("invalid_mechanism", factor=str(parent), proposal=proposal, error=str(exc))
        self.pool.keep(self.pool.exprs)
        return evidence

    def feedback(self, parents):
        if self.args.factor_level_scalar_only:
            return [(p, {name: self.pool.evaluate(p)[key] for name, key in
                         (("ic", "ic"), ("ric", "reward"), ("icir", "icir"))}) for p in parents]

        measured = []
        with ThreadPoolExecutor(max_workers=self.args.reasoning_workers) as workers:
            requests = [workers.submit(self.ask, "reasoning", p, nodes=self.nodes(p)) for p in parents]
            for parent, request in zip(parents, requests):
                if (reply := request.result()) is not None:
                    measured.append((parent, self.measure(parent, reply)))
        if self.args.shuffled_feedback:
            fields = ("delta_ic", "delta_ric") if self.args.mechanism_level_scalar else ("pn", "ps")
            rows = [row for _, edits in measured for row in edits]
            outcomes = [{key: row[key] for key in fields} for row in rows]
            random.shuffle(outcomes)
            for row, outcome in zip(rows, outcomes):
                row.update(outcome)
        return measured

    def evolve(self, parent, evidence, seen):
        tags = []
        if self.use_tags:
            tags = [dict(path=path, **node.causal_tag) for path, node in walk(parent) if hasattr(node, "causal_tag")]
        reply = self.ask("evolution", parent, tags=tags, evidence=evidence)
        if reply is None:
            return None
        if self.use_tags:
            for row in evidence:
                node = at(parent, row["path"])
                tag = getattr(node, "causal_tag", {})
                role = reply["roles"][row["id"]]
                tag["role"] = role
                test = {k: v for k, v in row.items() if k not in ("id", "path", "counterfactual")}
                tag.setdefault("tests", []).append(dict(round=self.step, role=role, **test))
                node.causal_tag = tag
        self.record("actor_feedback", factor=str(parent), evidence=evidence, roles=reply.get("roles", {}))
        children = []
        for proposal in reply["offspring"]:
            self.record("proposal", parent=str(parent), parent_id=parent.factor_id,
                        **{k: proposal[k] for k in ("expression", "provenance", "description", "evidence_refs")})
            try:
                child = parse(proposal["expression"], self.args)
                if str(child) in seen:
                    # Duplicates still count as submissions in the candidate distribution.
                    self.record("candidate", expression=str(child))
                    continue
                metrics = self.pool.evaluate(child)
            except (ValueError, IndexError) as exc:
                self.record("invalid", expression=proposal["expression"], error=str(exc))
                continue
            self.record("candidate", expression=str(child), orientation=1 if metrics["reward"] >= 0 else -1)
            child.provenance = proposal["provenance"]
            if self.use_tags:
                inherit_tags(parent, child, dict(parent_id=parent.factor_id, round=self.step, provenance=child.provenance))
            seen.add(str(child))
            children.append(child)
        return children

    def save(self):
        payload = self.pool.to_dict()
        members = self.pool.exprs
        payload.update(split="train", ablation=self.args.ablation, factor_ids=[e.factor_id for e in members],
                       chain_ids=[e.chain_id for e in members])
        if self.use_tags:
            payload["ast_tags"] = {e.factor_id: self.nodes(e) for e in members}
        save_json(self.log_dir / f"pool_{self.step}.json", payload)
        save_json(self.log_dir / "lineage.json", self.lineage)
        print(f"Round {self.step}: saved {len(members)} factors, pool RankIC={payload['utility']:+.6f}", flush=True)

    def train(self, seeds, on_round=None):
        self.pool.initialize([parse(text, self.args) for text in seeds])
        for expr in self.pool.exprs:
            self.assign_id(expr)
            self.lineage.append(dict(round=0, outcome="seed", child=str(expr), child_id=expr.factor_id,
                                     parent=None, parent_id=None, chain_id=expr.chain_id))
        self.save()
        if on_round is not None:
            on_round(0)
        for self.step in range(1, self.args.rounds + 1):
            started = time.monotonic()
            print(f"=== Iteration {self.step}/{self.args.rounds} ===", flush=True)
            parents = self.select_parents()
            seen, families = set(map(str, self.pool.exprs)), []
            for parent, evidence in self.feedback(parents):
                children = self.evolve(parent, evidence, seen)
                if children is not None:
                    families.append((parent, children))
                    print(f"  Actor {parent.factor_id}: {len(children)} new offspring", flush=True)
            if not families:
                raise RuntimeError("No parent received a complete Actor response this round")
            added = []
            for parent, child, decision in self.pool.update(families):
                if child is not None:
                    self.assign_id(child, parent)
                    added.append(str(child))
                decision.update(round=self.step, parent=str(parent), parent_id=parent.factor_id,
                                child=str(child) if child is not None else None,
                                child_id=child.factor_id if child is not None else None, chain_id=parent.chain_id,
                                outcome="replaced" if child is not None else "retained")
                self.lineage.append(decision)
                self.record("replacement", **decision)
            self.pool.keep(self.pool.exprs)
            self.record("update", offspring=sum(len(children) for _, children in families),
                        added=added, utility=self.pool.utility())
            self.save()
            if on_round is not None:
                on_round(self.step)
            print(f"  Critic admitted {len(added)} offspring in {time.monotonic() - started:.1f}s", flush=True)
        return self.pool.exprs
