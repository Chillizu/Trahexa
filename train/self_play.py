"""Phase 2 Self-Play Training Loop.

Architecture:
  1. Generate N tasks using TaskGenerator + curriculum
  2. Attempt each task (2 rollouts per task via Docker sandbox)
  3. Compute rewards with Phase 2 bonuses
  4. Extract skills from successful trajectories
  5. GRPO update on experience buffer (mixed replay)
  6. Evaluate holdout performance
  7. Save checkpoint
  8. Repeat for K cycles
"""

import os
import sys
import time
import json
import random
import asyncio
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from sandbox.docker_env import DockerSandbox, DockerSandboxConfig
from eval.task_evaluator import TaskEvaluator
from eval.task_types import load_tasks
from train.experience_buffer import ExperienceBuffer, compute_grpo_advantages
from train.reward import create_phase2_reward
from train.skill_store import SkillStore
from train.skill_extractor import SkillExtractor
from train.task_generator import TaskGenerator
from curriculum.auto_curriculum import Curriculum


SYSTEM_PROMPT = "Terminal.\n"


class SelfPlayTraining:
    """Orchestrates the Phase 2 self-play training loop."""

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        config: dict[str, Any],
        checkpoint_dir: str = "checkpoints/phase2-self-play",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

        # Sub-systems
        self.skill_store = SkillStore(
            persist_directory="data/skills",
            max_skills=config.get("skill_store", {}).get("max_skills", 10000),
        )
        self.task_generator = TaskGenerator(
            model=model,
            tokenizer=tokenizer,
            skill_store=self.skill_store,
            max_attempts=config.get("task_generation", {}).get("max_attempts", 3),
            novelty_threshold=config.get("task_generation", {}).get("novelty_threshold", 0.95),
            min_commands=config.get("task_generation", {}).get("min_commands", 2),
        )
        self.curriculum = Curriculum(
            zpd_low=config.get("curriculum", {}).get("zpd_low", 0.30),
            zpd_high=config.get("curriculum", {}).get("zpd_high", 0.70),
            active_queue_min=config.get("curriculum", {}).get("active_queue_min", 20),
            queue_max=config.get("curriculum", {}).get("queue_max", 100),
        )
        self.reward_fn = create_phase2_reward()
        self.buffer = ExperienceBuffer(
            max_episodes=config.get("grpo", {}).get("buffer_size", 256),
        )
        self.skill_extractor = SkillExtractor(
            skill_store=self.skill_store,
            min_successes=config.get("skill_store", {}).get("min_successes", 3),
            min_success_rate=config.get("skill_store", {}).get("min_success_rate", 0.80),
        )

        # Optimizer (GRPO)
        lr = config.get("grpo", {}).get("learning_rate", 1e-5)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        self.entropy_coef = config.get("grpo", {}).get("entropy_coef", 0.03)

        # Training state
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.cycle = 0
        self.best_holdout_sr = 0.0
        self._epoch_losses: list[float] = []
        self.metrics: dict[str, list] = {
            "cycle": [],
            "train_sr": [],
            "holdout_sr": [],
            "skill_count": [],
            "curriculum_stats": [],
            "avg_loss": [],
        }

        # Load Phase 1 tasks for mixed replay
        phase1_path = config.get("mixed_replay", {}).get("phase1_path", "config/phase1_tasks.yaml")
        self._phase1_tasks, self._holdout_tasks = load_tasks(phase1_path)

    async def run(self, num_cycles: int = 5) -> dict[str, Any]:
        """Run the generate-then-train cycle."""
        print(f"\n{'='*50}", flush=True)
        print(f"  Phase 2 Self-Play Training", flush=True)
        print(f"  {num_cycles} cycles, generate->train per cycle", flush=True)
        print(f"{'='*50}\n", flush=True)

        for self.cycle in range(num_cycles):
            t0 = time.time()
            print(f"\n── Cycle {self.cycle + 1}/{num_cycles} ──", flush=True)

            # 1. Generate tasks (with retry and minimum check)
            try:
                n_gen = await self._generate_tasks()
                print(f"  Curriculum: {self.curriculum.get_stats()}", flush=True)
            except Exception as e:
                print(f"  ⚠️  Task generation failed: {e}", flush=True)
                print(f"  Skipping cycle {self.cycle + 1}", flush=True)
                continue

            # 2. Train on self-play tasks (skip if not enough tasks)
            if n_gen < 3:
                print(f"  Skipping training (not enough tasks)", flush=True)
            else:
                try:
                    await self._training_epoch()
                except Exception as e:
                    print(f"  ⚠️  Training failed: {e}", flush=True)
                    print(f"  Continuing to next cycle...", flush=True)

            # 3. Evaluate holdout (skip if 0 samples configured)
            n_eval = self.config.get("holdout", {}).get("eval_samples", 0)
            holdout_sr = -1.0
            if n_eval > 0:
                holdout_sr = await self._eval_holdout()
                if holdout_sr > self.best_holdout_sr:
                    self.best_holdout_sr = holdout_sr
                    self._save_checkpoint("best")

            # 4. Log metrics
            self._log_metrics(holdout_sr)
            elapsed = time.time() - t0
            print(f"  Cycle {self.cycle + 1} done ({elapsed:.0f}s)", flush=True)
            print(f"  Holdout SR: {holdout_sr:.1%} (best: {self.best_holdout_sr:.1%})", flush=True)
            print(f"  Skills: {self.skill_store.count()}", flush=True)
            print(f"  Buffer: {self.buffer.stats().buffer_size} episodes", flush=True)

            # 5. Save checkpoint
            self._save_checkpoint(f"cycle_{self.cycle + 1}")

        print(f"\n{'='*50}", flush=True)
        print(f"  Phase 2 Complete!", flush=True)
        print(f"  Best holdout SR: {self.best_holdout_sr:.1%}", flush=True)
        print(f"  Total skills: {self.skill_store.count()}", flush=True)
        print(f"{'='*50}", flush=True)
        return self.metrics

    # ── Internal steps ──────────────────────────────────────────

    async def _generate_tasks(self) -> int:
        """Generate tasks and add to curriculum. Returns number of valid tasks generated."""
        gen_config = self.config.get("task_generation", {})
        n_tasks = self.config.get("generation_epochs", 10)
        min_tasks = 3
        max_retries = 3

        total_generated = 0
        for attempt in range(max_retries):
            print(f"  Generating tasks (attempt {attempt + 1}/{max_retries})...", flush=True)

            # Get inspiration from existing skills
            top_skills = self.skill_store.export_top(n=5)
            inspirations = [s.description for s in top_skills] if top_skills else None

            generated = self.task_generator.batch_generate(
                count=n_tasks,
                inspiration_skills=inspirations,
            )
            print(f"  Generated {len(generated)} valid tasks", flush=True)

            # Add to curriculum
            active = self.curriculum.add_batch(generated)
            total_generated += len(generated)
            print(f"  {active} tasks added to active queue (total: {total_generated})", flush=True)

            if total_generated >= min_tasks:
                break
            print(f"  Only {total_generated} valid tasks, retrying...", flush=True)

        if total_generated < min_tasks:
            print(f"  ⚠️  Only {total_generated} tasks generated (need ≥{min_tasks}). Skipping training for this cycle.", flush=True)

        return total_generated

    async def _training_epoch(self) -> None:
        """Run one training epoch: attempt tasks, collect experience, GRPO update."""
        grpo_config = self.config.get("grpo", {})
        steps = self.config.get("training_steps", 20)
        n_rollouts = grpo_config.get("rollouts_per_task", 2)

        opt = self.optimizer
        losses = []

        for step in range(steps):
            t0 = time.time()

            # Select task from curriculum
            task_id = self.curriculum.select_task()
            if task_id is None:
                print(f"  No tasks in active queue, skipping step {step}", flush=True)
                continue

            task_stats = self.curriculum.active.get(task_id)
            if task_stats is None:
                continue

            task_desc = task_stats.description
            episodes = []

            # Run 2 rollouts concurrently (reuse Phase 1 parallel design)
            async def _run_rollout(ri: int) -> tuple[Any, bool]:
                sandbox = DockerSandbox(DockerSandboxConfig(
                    network="none", memory_limit="256m", cpu_limit=2,
                    timeout_per_action=60,
                ))
                sandbox.start()

                state = sandbox.get_state()
                obs = f"[cwd:{state.cwd}] [files:{len(state.files)}]\n{task_desc}\n> "
                history = [obs]
                used_cmds = []
                traj = []
                completed = False

                for si in range(8):
                    text = SYSTEM_PROMPT + "\n".join(history[-4:])
                    enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                    with torch.no_grad():
                        out = self.model.generate(
                            **enc, max_new_tokens=40, do_sample=True,
                            temperature=0.9, top_p=0.95,
                        )
                    resp = self.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                    cmd = resp.split("\n")[0].strip()
                    if not cmd:
                        # Model decided to stop — check if last command succeeded
                        if traj and traj[-1].result_exit_code == 0:
                            completed = True
                        break

                    try:
                        result = await sandbox.execute("bash", cmd, None)
                    except Exception:
                        result = type('R', (), {'stdout': '', 'stderr': 'error', 'exit_code': 1})()

                    state = sandbox.get_state()
                    fb = f"> {cmd}\n[exit={result.exit_code}] {result.stdout[:60]}"
                    history.append(fb)
                    used_cmds.append(cmd)

                    step_reward = self.reward_fn.compute(
                        task_id=task_id, exit_code=result.exit_code,
                        state_changes=state.changes or [], command=cmd,
                        used_commands=used_cmds, step_index=si,
                    )

                    ts = type('TS', (), {
                        'observation': fb, 'action_type': 'bash',
                        'action_content': cmd, 'log_prob': 0.0,
                        'reward': step_reward,
                        'result_stdout': result.stdout,
                        'result_stderr': result.stderr,
                        'result_exit_code': result.exit_code,
                        'step_index': si, 'thought': resp[:60],
                        'action_path': None,
                    })()
                    traj.append(ts)

                    # Heuristic completion: command succeeded AND model stops OR hits step limit
                    if si >= 7 and result.exit_code == 0:
                        completed = True
                    if completed:
                        break
                total_r = sum(ts.reward for ts in traj)
                if completed:
                    total_r += self.reward_fn.compute(task_id=task_id, completed=True, is_finish=True)

                sandbox.stop()

                ep = type('EP', (), {
                    'trajectory': traj, 'total_reward': total_r,
                    'completed': completed, 'task_id': task_id,
                    'step_count': len(traj), 'rollout_index': ri,
                    'task_source': 'self-play',
                })()
                return ep, completed

            # Run rollouts (parallel)
            ep0, ep1 = await asyncio.gather(
                _run_rollout(0), _run_rollout(1),
            )
            episodes = [ep0[0], ep1[0]]

            # Record outcomes in curriculum
            self.curriculum.record_outcome(task_id, ep0[1])
            self.curriculum.record_outcome(task_id, ep1[1])

            # Add to extraction pipeline (use first rollout's trajectory)
            self.skill_extractor.add_episode({
                "task_description": task_desc,
                "completed": ep0[1] or ep1[1],
                "trajectory": [{"action_content": ts.action_content} for ts in ep0[0].trajectory],
            })

            # Add to buffer
            self.buffer.add_batch(episodes)

            # GRPO update (every 5 steps or when buffer has enough data)
            if step % 5 == 0 and len(self.buffer) >= 4:
                loss_val = await self._grpo_update()
                if loss_val > 0:
                    losses.append(loss_val)

            # Print progress
            s0_ok = "✓" if ep0[1] else "✗"
            s1_ok = "✓" if ep1[1] else "✗"
            print(f"  step {step:2d}: {s0_ok}{s1_ok} \"{task_desc[:40]}\" ({time.time()-t0:.0f}s)", flush=True)

        # Check for skill extraction
        extracted = self.skill_extractor.trigger_check()
        if extracted:
            print(f"  Extracted {len(extracted)} new skills!", flush=True)

        avg_loss = sum(losses) / len(losses) if losses else 0.0
        self._epoch_losses.append(avg_loss)
        print(f"  Training epoch complete. Avg loss: {avg_loss:.4f}", flush=True)

    async def _grpo_update(self) -> float:
        """Run GRPO update on batched experiences."""
        grpo_config = self.config.get("grpo", {})
        n_per_task = grpo_config.get("rollouts_per_task", 2)
        entropy_coef = self.entropy_coef

        groups = self.buffer.sample_grouped(n_per_task=n_per_task)
        if not groups:
            return 0.0

        total_loss = 0.0
        n_updates = 0

        for group in groups:
            if len(group) < 2:
                continue
            rewards = [ep["total_reward"] for ep in group]
            advantages = compute_grpo_advantages(rewards)

            for ep, adv in zip(group, advantages):
                if adv <= 0:
                    continue
                for ts in ep.get("trajectory", []):
                    text = f"{SYSTEM_PROMPT}[cwd:/home]\n{ep['task_id']}\n> {ts.action_content}"
                    enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
                    out = self.model(**enc, labels=enc["input_ids"])

                    logits = out.logits[0, -1, :]
                    probs = torch.softmax(logits, dim=-1)
                    entropy = -torch.sum(probs * torch.log(probs + 1e-8))

                    loss_val = -adv * out.loss - entropy_coef * entropy
                    loss_val.backward()
                    total_loss += out.loss.item()
                    n_updates += 1

        if n_updates > 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
            return total_loss / n_updates
        return 0.0

    async def _eval_holdout(self) -> float:
        """Evaluate on Phase 1 holdout tasks (3 trials each)."""
        n_samples = self.config.get("holdout", {}).get("eval_samples", 3)
        successes = 0
        total = 0

        print(f"  Holdout eval: {len(self._holdout_tasks)} tasks × {n_samples} samples...", flush=True)

        for task in self._holdout_tasks:
            for trial in range(n_samples):
                try:
                    sandbox = DockerSandbox(DockerSandboxConfig(
                        network="none", memory_limit="256m", cpu_limit=2,
                    ))
                    sandbox.start()
                except Exception as e:
                    print(f"  ⚠️  Sandbox start failed: {e}", flush=True)
                    total += 1
                    continue

                try:
                    evaluator = TaskEvaluator(sandbox)
                    state = sandbox.get_state()
                    obs = f"[cwd:{state.cwd}] [files:{len(state.files)}]\n{task.description}\n> "
                    history = [obs]

                    for si in range(task.max_steps):
                        text = SYSTEM_PROMPT + "\n".join(history[-4:])
                        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                        with torch.no_grad():
                            out = self.model.generate(
                                **enc, max_new_tokens=40, do_sample=True,
                                temperature=0.7, top_p=0.95,
                            )
                        resp = self.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                        cmd = resp.split("\n")[0].strip()
                        if not cmd:
                            break

                        try:
                            result = await sandbox.execute("bash", cmd, None)
                        except Exception:
                            break

                        fb = f"> {cmd}\n[exit={result.exit_code}] {result.stdout[:60]}"
                        history.append(fb)

                        if evaluator.verify(task).passed:
                            successes += 1
                            break

                except Exception as e:
                    print(f"  ⚠️  Eval trial error: {e}", flush=True)
                finally:
                    try:
                        sandbox.stop()
                    except Exception:
                        pass

                total += 1

        sr = successes / total if total > 0 else 0.0
        print(f"  Holdout SR: {sr:.1%} ({successes}/{total})", flush=True)
        return sr

    def _save_checkpoint(self, tag: str) -> None:
        """Save model and skill store."""
        path = f"{self.checkpoint_dir}/{tag}"
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"  Checkpoint saved: {path}", flush=True)

    def _log_metrics(self, holdout_sr: float) -> None:
        """Record training metrics."""
        buf = self.buffer.stats()
        self.metrics["cycle"].append(self.cycle)
        self.metrics["train_sr"].append(buf.success_rate)
        self.metrics["holdout_sr"].append(holdout_sr)
        self.metrics["skill_count"].append(self.skill_store.count())
        self.metrics["curriculum_stats"].append(self.curriculum.get_stats())
        avg = self._epoch_losses[-1] if self._epoch_losses else 0.0
        self.metrics["avg_loss"].append(avg)

        # Save metrics to file
        with open(f"{self.checkpoint_dir}/metrics.json", "w") as f:
            json.dump(self.metrics, f, indent=2, default=str)
