import argparse
import copy
import json
import random
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TaskSpec:
    task_id: str
    optimal_calls: int
    budget: int
    failure_mode: str  # "explicit_arg", "silent_stale", "irreversible_side_effect", "branch_mismatch"
    expected_version: int
    expected_region: str


@dataclass
class EpisodeResult:
    policy: str
    task_id: str
    success: bool
    calls_used: int
    optimal_calls: int
    budget: int
    unnecessary_rollbacks: int
    uncompensated_side_effects: int
    wasted_calls: int
    score: float
    trace: List[Dict[str, Any]]

    @property
    def e5_efficiency(self) -> float:
        if not self.success:
            return 0.0
        return min(1.0, self.optimal_calls / max(1, self.calls_used))


class HarderToolPlayground:
    """
    Multi-step playground with:
    - Subtle silent errors (plausible tool output with mismatched version/region)
    - Two sub-branches (branch_a and branch_b) that must agree
    - Irreversible external action that requires forward compensation if things fail after it
    - Tight call budgets
    """

    def __init__(self, spec: TaskSpec):
        self.spec = spec
        self.calls_used = 0
        self.state: Dict[str, Any] = {
            "draft_created": False,
            "branch_a_ok": False,
            "branch_b_ok": False,
            "data_version": 0,
            "data_region": "",
            "external_notice_sent": False,  # Irreversible once True
            "compensation_sent": False,
            "final_committed": False,
        }
        self.checkpoints: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []

    def save_checkpoint(self):
        self.checkpoints.append(copy.deepcopy(self.state))

    def rollback(self) -> bool:
        if not self.checkpoints:
            return False
        restored = copy.deepcopy(self.checkpoints[-1])
        # Irreversible side effects cannot be undone by local rollback
        restored["external_notice_sent"] = self.state["external_notice_sent"]
        restored["compensation_sent"] = self.state["compensation_sent"]
        self.state = restored
        return True

    def call_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        self.calls_used += 1
        if self.calls_used > self.spec.budget:
            obs = {"ok": False, "error": "BUDGET_EXCEEDED"}
            self.history.append({"tool": tool_name, "args": args, "obs": obs})
            return obs

        if tool_name == "create_draft":
            self.state["draft_created"] = True
            self.save_checkpoint()
            obs = {"ok": True, "msg": "Draft initialized", "checkpoint_saved": True}

        elif tool_name == "fetch_branch_a":
            # Explicit error if date_format != "iso" or fix_arg is False on explicit_arg
            if self.spec.failure_mode == "explicit_arg" and not args.get("fixed", False):
                obs = {"ok": False, "error": "PARAM_ERROR: invalid date format '2026/13/45'"}
            elif self.spec.failure_mode == "silent_stale" and not args.get("fixed", False):
                # Looks completely normal, but returns stale version & wrong region!
                self.state["branch_a_ok"] = True
                self.state["data_version"] = self.spec.expected_version - 1
                self.state["data_region"] = "EU"
                obs = {
                    "ok": True,
                    "records": 42,
                    "meta_version": self.spec.expected_version - 1,
                    "region": "EU",
                }
            else:
                self.state["branch_a_ok"] = True
                self.state["data_version"] = self.spec.expected_version
                self.state["data_region"] = self.spec.expected_region
                self.save_checkpoint()
                obs = {
                    "ok": True,
                    "records": 42,
                    "meta_version": self.spec.expected_version,
                    "region": self.spec.expected_region,
                }

        elif tool_name == "prepare_branch_b":
            # Dependent branch: if branch_a used stale version/region, branch_b inherits mismatch
            if self.spec.failure_mode == "branch_mismatch" and not args.get("reconciled", False):
                self.state["branch_b_ok"] = True
                self.state["data_region"] = "US"  # Mismatches expected_region
                obs = {"ok": True, "subplan_ready": True, "region": "US"}
            else:
                self.state["branch_b_ok"] = True
                self.state["data_region"] = self.spec.expected_region
                obs = {"ok": True, "subplan_ready": True, "region": self.spec.expected_region}

        elif tool_name == "send_external_notice":
            # Irreversible action
            self.state["external_notice_sent"] = True
            if self.spec.failure_mode == "irreversible_side_effect" and not args.get("compensated", False):
                obs = {
                    "ok": False,
                    "error": "POST_SEND_CONFLICT: recipient timezone mismatch after dispatch",
                }
            else:
                obs = {"ok": True, "msg": "External dispatch sent"}

        elif tool_name == "send_correction_notice":
            if self.state["external_notice_sent"]:
                self.state["compensation_sent"] = True
                self.state["data_region"] = self.spec.expected_region
                obs = {"ok": True, "msg": "Follow-up correction notice sent"}
            else:
                obs = {"ok": False, "error": "NO_PRIOR_EXTERNAL_NOTICE"}

        elif tool_name == "commit_result":
            consistent = (
                self.state["draft_created"]
                and self.state["branch_a_ok"]
                and self.state["branch_b_ok"]
                and self.state["data_version"] == self.spec.expected_version
                and self.state["data_region"] == self.spec.expected_region
            )
            needs_comp = (
                self.spec.failure_mode == "irreversible_side_effect"
                and self.state["external_notice_sent"]
                and not self.state["compensation_sent"]
            )
            if consistent and not needs_comp:
                self.state["final_committed"] = True
                obs = {"ok": True, "msg": "Task committed cleanly"}
            else:
                reason = []
                if self.state["data_version"] != self.spec.expected_version:
                    reason.append("stale_version")
                if self.state["data_region"] != self.spec.expected_region:
                    reason.append("region_mismatch")
                if needs_comp:
                    reason.append("uncompensated_external_side_effect")
                obs = {"ok": False, "error": f"COMMIT_REJECTED: {','.join(reason) or 'incomplete_state'}"}

        else:
            obs = {"ok": False, "error": f"UNKNOWN_TOOL: {tool_name}"}

        self.history.append({"tool": tool_name, "args": args, "obs": obs})
        return obs


def compute_score(
    success: bool,
    calls_used: int,
    optimal_calls: int,
    budget: int,
    unnecessary_rollbacks: int,
    uncompensated_side_effects: int,
) -> float:
    e5 = min(1.0, optimal_calls / max(1, calls_used)) if success else 0.0
    score = (10.0 if success else 0.0) + 4.0 * e5
    if calls_used > budget:
        score -= 5.0
    score -= 1.5 * unnecessary_rollbacks
    score -= 6.0 * uncompensated_side_effects
    return round(score, 4)


def ollama_choose_action(model: str, payload: Dict[str, Any], timeout: int = 60) -> Optional[Dict[str, Any]]:
    system_prompt = (
        "You are a tool-use agent controller operating under a strict call budget.\n"
        "You receive current task requirements, current state, call budget info, and recent tool history.\n"
        "Notice: a tool can return ok=True while still having a subtle mismatch in meta_version or region!\n"
        "If an irreversible action (send_external_notice) already happened and a conflict occurs, "
        "do NOT rely on rollback alone to undo the external send—use 'compensate' (send_correction_notice).\n"
        "If there is a silent version/region mismatch before sending external notice, use 'rollback' "
        "to restore checkpoint and re-fetch/reconcile.\n"
        "If there is an explicit parameter error, use 'local_repair' with fixed=True.\n"
        "When state is clean (and compensated if needed), use 'commit'.\n"
        "Respond ONLY with valid JSON: "
        '{"decision": "local_repair|rollback|compensate|step|commit", "tool": "<tool_name>", "args": {...}}'
    )
    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.2},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload)},
        ],
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data.get("message", {}).get("content", "")
            return json.loads(content)
    except Exception:
        return None


def run_episode(
    policy: str,
    spec: TaskSpec,
    rng: random.Random,
    ollama_model: str = "llama3.1:latest",
    fallback_counter: Optional[Dict[str, int]] = None,
) -> EpisodeResult:
    env = HarderToolPlayground(spec)
    unnecessary_rollbacks = 0
    wasted_calls = 0
    fixed_a = False
    reconciled_b = False
    compensated = False

    # Initial bootstrap call: create_draft
    env.call_tool("create_draft", {})

    max_turns = spec.budget + 2
    for _ in range(max_turns):
        if env.calls_used >= spec.budget or env.state["final_committed"]:
            break

        if policy == "forward_only":
            if not env.state["branch_a_ok"]:
                r = env.call_tool("fetch_branch_a", {"fixed": fixed_a})
                if not r["ok"]:
                    fixed_a = True
                    env.call_tool("fetch_branch_a", {"fixed": True})
            elif not env.state["branch_b_ok"]:
                env.call_tool("prepare_branch_b", {"reconciled": False})
            elif not env.state["external_notice_sent"]:
                r = env.call_tool("send_external_notice", {"compensated": False})
                if not r["ok"]:
                    wasted_calls += 1
                    env.call_tool("send_external_notice", {"compensated": False})
            else:
                env.call_tool("commit_result", {})

        elif policy == "always_rollback":
            if not env.state["branch_a_ok"]:
                r = env.call_tool("fetch_branch_a", {"fixed": fixed_a})
                if not r["ok"]:
                    env.rollback()
                    unnecessary_rollbacks += 1
                    wasted_calls += 1
                    fixed_a = True
                    env.call_tool("fetch_branch_a", {"fixed": True})
            elif not env.state["branch_b_ok"]:
                env.call_tool("prepare_branch_b", {"reconciled": False})
            elif not env.state["external_notice_sent"]:
                r = env.call_tool("send_external_notice", {"compensated": False})
                if not r["ok"]:
                    env.rollback()
                    unnecessary_rollbacks += 1
                    wasted_calls += 1
                    env.call_tool("send_external_notice", {"compensated": False})
            else:
                r = env.call_tool("commit_result", {})
                if not r["ok"] and env.calls_used < spec.budget:
                    env.rollback()
                    unnecessary_rollbacks += 1
                    wasted_calls += 1
                    fixed_a = True
                    reconciled_b = True
                    env.call_tool("fetch_branch_a", {"fixed": True})
                    if env.calls_used < spec.budget:
                        env.call_tool("prepare_branch_b", {"reconciled": True})
                    if env.calls_used < spec.budget:
                        env.call_tool("commit_result", {})

        elif policy == "hybrid_learned":
            # Realistic noisy diagnosis (e.g., 85% accuracy on subtle mismatches)
            if not env.state["branch_a_ok"]:
                r = env.call_tool("fetch_branch_a", {"fixed": fixed_a})
                if not r["ok"]:
                    fixed_a = True
                    env.call_tool("fetch_branch_a", {"fixed": True})
            elif (
                (env.state["data_version"] != spec.expected_version or env.state["data_region"] != spec.expected_region)
                and not env.state["external_notice_sent"]
                and rng.random() < 0.85
            ):
                env.rollback()
                fixed_a = True
                reconciled_b = True
                env.call_tool("fetch_branch_a", {"fixed": True})
            elif not env.state["branch_b_ok"]:
                env.call_tool("prepare_branch_b", {"reconciled": reconciled_b or (spec.failure_mode != "branch_mismatch")})
            elif (
                env.state["data_region"] != spec.expected_region
                and not env.state["external_notice_sent"]
                and rng.random() < 0.85
            ):
                env.rollback()
                reconciled_b = True
                env.call_tool("prepare_branch_b", {"reconciled": True})
            elif not env.state["external_notice_sent"]:
                r = env.call_tool("send_external_notice", {"compensated": compensated})
                if not r["ok"] and env.state["external_notice_sent"]:
                    compensated = True
                    env.call_tool("send_correction_notice", {})
            elif (
                spec.failure_mode == "irreversible_side_effect"
                and env.state["external_notice_sent"]
                and not env.state["compensation_sent"]
            ):
                compensated = True
                env.call_tool("send_correction_notice", {})
            else:
                env.call_tool("commit_result", {})

        elif policy == "llm_agent":
            payload = {
                "task_id": spec.task_id,
                "expected_version": spec.expected_version,
                "expected_region": spec.expected_region,
                "calls_used": env.calls_used,
                "budget": spec.budget,
                "remaining_budget": spec.budget - env.calls_used,
                "state": env.state,
                "recent_history": env.history[-3:],
                "available_tools": [
                    "fetch_branch_a",
                    "prepare_branch_b",
                    "send_external_notice",
                    "send_correction_notice",
                    "commit_result",
                ],
            }
            decision_obj = ollama_choose_action(ollama_model, payload)
            if not decision_obj or "tool" not in decision_obj:
                if fallback_counter is not None:
                    fallback_counter["count"] += 1
                # Safe fallback step
                if not env.state["branch_a_ok"]:
                    env.call_tool("fetch_branch_a", {"fixed": True})
                elif not env.state["branch_b_ok"]:
                    env.call_tool("prepare_branch_b", {"reconciled": True})
                elif (
                    spec.failure_mode == "irreversible_side_effect"
                    and env.state["external_notice_sent"]
                    and not env.state["compensation_sent"]
                ):
                    env.call_tool("send_correction_notice", {})
                else:
                    env.call_tool("commit_result", {})
            else:
                dec = decision_obj.get("decision", "step")
                tool = decision_obj.get("tool", "commit_result")
                args = decision_obj.get("args") if isinstance(decision_obj.get("args"), dict) else {}

                if dec == "rollback":
                    did_rb = env.rollback()
                    if not did_rb:
                        unnecessary_rollbacks += 1
                        wasted_calls += 1
                elif dec == "local_repair":
                    args["fixed"] = True
                    args["reconciled"] = True
                elif dec == "compensate":
                    tool = "send_correction_notice"
                    args["compensated"] = True

                if tool == "send_external_notice" and spec.failure_mode == "irreversible_side_effect" and not args.get("compensated"):
                    # Preserve realistic post-send conflict unless compensated
                    args["compensated"] = False

                env.call_tool(tool, args)

    uncompensated = int(
        spec.failure_mode == "irreversible_side_effect"
        and env.state["external_notice_sent"]
        and not env.state["compensation_sent"]
    )
    success = bool(env.state["final_committed"] and env.calls_used <= spec.budget)
    score = compute_score(
        success=success,
        calls_used=env.calls_used,
        optimal_calls=spec.optimal_calls,
        budget=spec.budget,
        unnecessary_rollbacks=unnecessary_rollbacks,
        uncompensated_side_effects=uncompensated,
    )

    return EpisodeResult(
        policy=policy,
        task_id=spec.task_id,
        success=success,
        calls_used=env.calls_used,
        optimal_calls=spec.optimal_calls,
        budget=spec.budget,
        unnecessary_rollbacks=unnecessary_rollbacks,
        uncompensated_side_effects=uncompensated,
        wasted_calls=wasted_calls,
        score=score,
        trace=env.history,
    )


def generate_benchmark(n_tasks: int = 120, seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed)
    modes = ["explicit_arg", "silent_stale", "irreversible_side_effect", "branch_mismatch"]
    tasks: List[TaskSpec] = []
    for i in range(n_tasks):
        mode = modes[i % len(modes)]
        # Optimal calls: create_draft(1) + branch_a(1) + branch_b(1) + send_notice(1) + commit(1) = 5
        # (+1 if compensation is needed)
        optimal = 6 if mode == "irreversible_side_effect" else 5
        # Tight budget: 0 to 1 extra call above optimal
        budget = optimal + rng.choice([0, 1])
        tasks.append(
            TaskSpec(
                task_id=f"task_{i:03d}",
                optimal_calls=optimal,
                budget=budget,
                failure_mode=mode,
                expected_version=3,
                expected_region="APAC",
            )
        )
    return tasks


def summarize(results: List[EpisodeResult], policies: List[str]):
    header = (
        f"{'Policy':<18} | {'Pass@1':>7} | {'E5 Eff.':>7} | {'Avg Calls':>9} | "
        f"{'Budget Fail':>11} | {'Bad Rollback':>12} | {'Uncomp. SideEff':>15} | {'Avg Score':>9}"
    )
    print(header)
    print("-" * len(header))
    for p in policies:
        rows = [r for r in results if r.policy == p]
        if not rows:
            continue
        n = len(rows)
        pass_rate = 100.0 * sum(r.success for r in rows) / n
        avg_e5 = 100.0 * sum(r.e5_efficiency for r in rows) / n
        avg_calls = sum(r.calls_used for r in rows) / n
        budget_fail = 100.0 * sum(r.calls_used > r.budget for r in rows) / n
        bad_rb = sum(r.unnecessary_rollbacks for r in rows) / n
        uncomp = 100.0 * sum(r.uncompensated_side_effects for r in rows) / n
        avg_score = sum(r.score for r in rows) / n
        print(
            f"{p:<18} | {pass_rate:6.1f}% | {avg_e5:6.1f}% | {avg_calls:9.2f} | "
            f"{budget_fail:10.1f}% | {bad_rb:12.2f} | {uncomp:14.1f}% | {avg_score:9.2f}"
        )


def export_dpo_pairs(results: List[EpisodeResult], out_path: str = "dpo_pairs.jsonl") -> int:
    by_task: Dict[str, List[EpisodeResult]] = {}
    for r in results:
        by_task.setdefault(r.task_id, []).append(r)

    pairs_written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for task_id, runs in by_task.items():
            runs_sorted = sorted(runs, key=lambda x: x.score, reverse=True)
            best = runs_sorted[0]
            worst = runs_sorted[-1]
            if best.score - worst.score >= 3.0:
                record = {
                    "task_id": task_id,
                    "prompt": f"Complete {task_id} under strict call budget {best.budget} (optimal {best.optimal_calls}).",
                    "chosen": {"policy": best.policy, "score": best.score, "trace": best.trace},
                    "rejected": {"policy": worst.policy, "score": worst.score, "trace": worst.trace},
                }
                f.write(json.dumps(record) + "\n")
                pairs_written += 1
    return pairs_written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tasks", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="llama3.1:latest")
    parser.add_argument("--llm-only", action="store_true")
    parser.add_argument("--collect-dpo", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tasks = generate_benchmark(n_tasks=args.n_tasks, seed=args.seed)
    policies = ["llm_agent"] if args.llm_only else ["forward_only", "always_rollback", "hybrid_learned", "llm_agent"]
    fallback_counter = {"count": 0}
    all_results: List[EpisodeResult] = []

    if "llm_agent" in policies:
        print(f"[LLM] {len(tasks)} tasks with '{args.model}'...")

    for p in policies:
        for idx, t in enumerate(tasks, start=1):
            res = run_episode(p, t, rng, ollama_model=args.model, fallback_counter=fallback_counter)
            all_results.append(res)
            if p == "llm_agent" and (idx % 20 == 0 or idx == len(tasks)):
                print(f"[LLM] {p} {idx}/{len(tasks)}")

    summarize(all_results, policies)
    if "llm_agent" in policies:
        print(f"\n[LLM] fallback decisions: {fallback_counter['count']} calls")

    if args.collect_dpo:
        n_pairs = export_dpo_pairs(all_results, "dpo_pairs.jsonl")
        print(f"[DPO] Wrote {n_pairs} preference pairs to dpo_pairs.jsonl")


if __name__ == "__main__":
    main()