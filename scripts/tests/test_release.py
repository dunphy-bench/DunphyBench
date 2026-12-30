"""Run with python scripts/tests/test_release.py. All writes use temporary directories."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import run_experiment as runner  # noqa: E402
import summarize  # noqa: E402
import memento_replay as replay  # noqa: E402
from memento import probe  # noqa: E402
from memento.data import load_instances  # noqa: E402


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.queue = self.root / "queue"

    def init(self):
        args = ["run_experiment.py", "init", "grid", "--root", str(self.root),
                "--configs", "mem-none_tools-none", "--data-dir", str(runner.REPO / "data/test")]
        with patch.object(sys, "argv", args):
            runner.main()

    def test_retry_and_reinit(self):
        self.init()
        task = min((self.queue / "pending").glob("*.json"))
        legacy = task.stem + ".w000.w001.json"
        task.rename(self.queue / "failed" / legacy)
        runner._requeue_failed(self.queue)
        self.assertEqual(json.loads(task.read_text())["attempt"], 2)
        task.rename(self.queue / "done" / legacy)
        self.init()
        self.assertEqual(len(list((self.queue / "pending").glob("*.json"))), 149)

    def test_crash_limit(self):
        self.init()
        task = min((self.queue / "pending").glob("*.json"))
        running = self.queue / "running" / (task.stem + ".w001.json")
        for attempt in range(1, runner.MAX_ATTEMPTS + 1):
            self.assertEqual(json.loads(task.read_text())["attempt"], attempt)
            task.rename(running)
            runner._recover_crashes(self.queue, {1})
            self.assertTrue(running.exists())
            runner._recover_crashes(self.queue, set())
            runner._requeue_failed(self.queue)
        self.assertFalse(task.exists())
        self.assertTrue((self.queue / "failed" / task.name).exists())

    def test_worker_startup_failure(self):
        self.init()
        args = ["run_experiment.py", "run", "--root", str(self.root), "--workers", "1"]
        with patch.object(sys, "argv", args), patch.object(runner.subprocess, "Popen") as worker, \
                patch.object(runner.time, "sleep"):
            worker.return_value.poll.return_value = 1
            worker.return_value.returncode = 1
            with self.assertRaisesRegex(SystemExit, "All workers"):
                runner.main()
            worker.assert_called_once()

    def test_summary_roots(self):
        roots = [self.root / name for name in ("grid", "scaling", "other-model")]
        for root, subset in zip(roots, ("N1M19", "N1M4", "N1M19")):
            run = root / f"{subset}_explicit_easy_config_full"
            run.mkdir(parents=True)
            (run / "results.jsonl").write_text('{"instance_id":"a"}\n')
        self.assertEqual(len(summarize.load(roots[:2])), 2)
        with self.assertRaisesRegex(ValueError, "appears in both"):
            summarize.load(roots)

    def test_recover_recorded_worker_outcomes(self):
        self.init()
        tasks = sorted((self.queue / "pending").glob("*.json"))[:3]
        for task, state, error in zip(tasks, ("done", "failed", "failed"),
                                      ("", "FatalAgentError: bad request", "transient")):
            spec = json.loads(task.read_text())
            spec.update(state=state, error=error)
            task.write_text(json.dumps(spec))
            task.rename(self.queue / "running" / (task.stem + ".w002.json"))
        runner._recover_crashes(self.queue, set())
        runner._requeue_failed(self.queue)
        self.assertTrue((self.queue / "done" / tasks[0].name).exists())
        self.assertTrue((self.queue / "failed" / tasks[1].name).exists())
        self.assertEqual(json.loads(tasks[2].read_text())["attempt"], 2)
        self.assertEqual(len(list((self.queue / "pending").glob("*.json"))), 148)

    def test_subset_selection(self):
        data = runner.REPO / "data/test"
        with self.assertRaisesRegex(ValueError, "single subset"):
            load_instances(data)
        expected = {}
        for path in data.glob("N*_*.json"):
            subset = path.name.split("_")[0]
            for item in json.loads(path.read_text()):
                iid = item["instance_id"]
                sd = self.root / f"{subset}_{item['type']}_hard_memento_full" / iid
                log = {"instance_id": iid, "subset": subset}
                self.assertEqual(replay.replay_instance(data, sd, log), item)
                if subset == "N1M19":
                    expected[iid] = item
                    sd.mkdir(parents=True)
                    (sd / "interaction.json").write_text(json.dumps(log))
                    self.assertEqual(replay.replay_instance(data, sd, {"instance_id": iid}), item)
        with patch.object(probe, "TRAJ", self.root), patch.object(probe, "DATA", data):
            sessions = probe.sessions()
        self.assertEqual(len(sessions), 50)
        for _, session, _ in sessions:
            self.assertEqual(session.instance, expected[session.instance_id])

    def test_replay_resume_and_metrics(self):
        out = self.root / "replay.jsonl"
        sd = self.root / "session"
        sd.mkdir()
        (sd / "interaction.json").write_text("{}")

        def row(control, final, choice):
            return json.dumps(dict(session=str(sd), control=control, is_last=final, logged_type="submit",
                                   our_type="submit", our_detail=choice, golden="A", is_correct_logged=True,
                                   input_tokens=100, seconds=1, replay_start=True)) + "\n"

        out.write_text(row("soft", True, "A") + row("oracle", False, "A") + '{"broken":')
        self.assertEqual(replay.completed_controls(out), {str(sd): {"soft"}})
        self.assertEqual(list(replay.summarize(out)), ["soft"])
        args = ["replay", "--sessions", str(sd), "--data-dir", "data/test", "--service", "mock",
                "--out", str(out), "--controls", "soft,oracle", "--oracle", "mock", "--verdict-emb", "mock"]

        def finish(path, controls, a, lock, fout):
            self.assertEqual(controls, ["oracle"])
            fout.write(row("oracle", True, "B"))
            return {"session": str(path)}

        with patch.object(sys, "argv", args), patch.object(replay, "replay_session", side_effect=finish) as run, \
                patch("builtins.print"):
            replay.main()
            replay.main()
            run.assert_called_once()
        stats = replay.summarize(out)
        self.assertEqual(stats["oracle"]["turns"], 1)
        self.assertEqual(stats["oracle"]["final_submit_golden"], 0)
        self.assertEqual(stats["soft"]["final_submit_golden"], 1)

    def test_failed_replay_publishes_no_partial_results(self):
        sd = self.root / "session"
        (sd / "images").mkdir(parents=True)
        turns = [{"turn": i, "env_label": "Env A", "parsed": {"action_type": "SubmitAction"}}
                 for i in (1, 2)]
        log = {"subset": "N1M19", "instance_id": "exp_0001", "turn_attribution": "observed",
               "env_pool": [{"env_label": "Env A", "is_golden": True}], "turns": turns}
        (sd / "interaction.json").write_text(json.dumps(log))
        for i in (1, 2):
            (sd / "images" / f"turn_{i:04d}_ego.jpg").touch()
        out = self.root / "replay.jsonl"
        args = ["replay", "--sessions", str(sd), "--service", "mock", "--out", str(out),
                "--data-dir", str(runner.REPO / "data/test")]
        reply = ('{"action":"submit","action_parameters":{"chosen_env":"Env A"}}', None, None)
        with patch.object(sys, "argv", args), patch.object(replay, "ControlAgent") as cls, \
                patch.object(replay.Image, "open"), patch.object(replay, "_jpeg_b64", return_value=""), \
                patch.object(replay.traceback, "print_exc"), patch("builtins.print"):
            agent = cls.return_value
            agent.last_usage, agent.last_memory = {}, {}
            agent.act.side_effect = [reply, RuntimeError("interrupted"), reply, reply]
            with self.assertRaisesRegex(SystemExit, "1 replay sessions failed"):
                replay.main()
            self.assertEqual(out.read_text(), "")
            agent.on_session_end.assert_called_once()
            replay.main()
            replay.main()
            self.assertEqual(agent.act.call_count, 4)
            self.assertEqual(len(agent.reset.call_args.args[0]["requirements"]), 7)
        self.assertEqual(replay.summarize(out)["soft"]["turns"], 2)

    def test_stable_question_sampling(self):
        code = """
from pathlib import Path
from types import SimpleNamespace
from memento.qa import question_rng, env_questions
from memento.sim_labels import EnvHistory
s = SimpleNamespace(session_dir=Path("run/exp_0001"), instance={"requirements": []}, key="test")
rng = question_rng(s)
h = EnvHistory()
h.rooms_by_type["Bedroom"] = {"r"}
h.floor_seen_rooms.add("r")
house = {"floor_materials": {"Bedroom": "Wood", "Bathroom": "Tile", "Kitchen": "Stone", "LivingRoom": "Carpet"}}
print([env_questions(s, "A", h, house, {}, {}, rng) for _ in range(6)])
"""
        def sample(seed):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=str(runner.REPO / "src"))
            return subprocess.check_output([sys.executable, "-c", code], env=env)
        self.assertEqual(sample("1"), sample("37"))

    def test_house_budget_across_switches(self):
        from evaluation.engine.session import EvalConfig, EvalSession
        cfg = EvalConfig("N1M19", "explicit", self.root, max_steps_per_env=3, max_steps_per_session=12,
                         shuffle_envs=False, save_images=False, log_sim=False)
        instance = dict(instance_id="test", golden_env_id="a", total_requirements=1,
                        environments=[dict(env_id="a", is_golden=True, satisfaction_count=1),
                                      dict(env_id="b", is_golden=False, distractor_tier="medium", satisfaction_count=0)])
        agent = Mock(last_usage={}, last_prompt=None)
        agent.act.side_effect = [(json.dumps({"action": "switch_env", "action_parameters": {"target": target}}),
                                  None, None) for target in ("prev", "next", "prev", 0, "prev", "next")]
        session = EvalSession(instance, agent, cfg, "run", keep_controller=True)
        with patch.object(session, "_load_env") as load, patch.object(session, "_save"), \
                patch.object(session, "_build_obs", return_value={"forced_switch": False, "forced_submit": False}), \
                patch("builtins.print"):
            result = session.run()
        self.assertEqual(result["termination_reason"], "all_envs_exhausted")
        self.assertEqual(result["total_steps"], 6)
        self.assertEqual([t["step_in_env"] for t in session.turns], [1, 2, 1, 3, 2, 3])
        self.assertEqual([t["execution"]["success"] for t in session.turns], [False, True, True, False, False, False])
        self.assertEqual(load.call_count, 4)

    def test_probe_scoring_and_retries(self):
        f = self.root / "interaction.json"
        f.write_text(json.dumps(dict(instance_id="exp_0001", turns=[])))
        qs = [dict(session=str(f), t=0, left=[], question=q, answer="yes", kind="yesno", family="temporal_order",
                   env=None, tier="easy", track="explicit", probe="end") for q in ("first", "second")]
        (self.root / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
        args = SimpleNamespace(memory="none", service=None, shard_i=0, shard_n=1, vllm="mock")

        def reply(token):
            content = [{"top_logprobs": [{"token": token, "logprob": -0.5}]}]
            return {"choices": [{"logprobs": {"content": content}}], "usage": {"prompt_tokens": 4}}

        with patch.object(probe, "OUT", self.root), patch("builtins.print"), \
                patch.object(probe, "post", side_effect=[TimeoutError(), reply("banana"), reply(" Yes")]) as post:
            self.assertEqual(probe.ask(args), 1)
            probe.report(args)
            report = (self.root / "report.md").read_text()
            self.assertIn("| none | 2 / 2 | 1 | 1 |", report)
            self.assertIn("| none | 0.0 |", report)
            self.assertEqual(probe.ask(args), 0)
            self.assertEqual(probe.ask(args), 0)
            self.assertEqual(post.call_count, 3)
            probe.report(args)
            report = (self.root / "report.md").read_text()
            self.assertIn("| none | 2 / 2 | 0 | 1 |", report)
            self.assertIn("| none | 50.0 |", report)
        self.assertIsNone(probe.choose_answer([], ["yes", "no"]))

    def test_probe_history_and_boundary(self):
        from memento.data import _turn_to_step
        turns = [dict(turn=i, env_label="A", parsed={"observation": "X" * 110},
                      response={"raw_text": '{"action":"navigate","action_parameters":{"command":"MoveAhead"}}'})
                 for i in range(1, 53)]
        log = dict(turns=turns, env_pool=[])
        steps = [_turn_to_step(t, self.root) for t in turns]
        self.assertEqual(probe.RECENT_CHARS, 50 * runner.CHARS_PER_TURN)
        for memory in ("text_recent50", "multimodal_recent50"):
            parts = probe.memory_content(memory, log, steps, 52, {}, None)
            text = "".join(p["text"] for p in parts)
            self.assertEqual(text.count("[Turn "), 50)
            self.assertEqual(text.count("navigate → MoveAhead"), 50)
        steps = steps[:6]
        for step, env in zip(steps, "ABABCD"):
            step.env_label = env
        t = probe.probe_points(steps)["k3"]
        self.assertEqual(t, 5)
        self.assertEqual(probe.left_houses(steps, t), list("ABC"))
        with patch.object(probe, "post", return_value={}) as post:
            probe.memory_content("memento", log, steps, t, {"done": 0, "sid": "s"}, SimpleNamespace(service="mock"))
            self.assertEqual(post.call_args.args[1]["probe_envs"], list("ABC"))
            self.assertEqual(post.call_count, 6)

    def test_service_probe_includes_last_departure(self):
        from memento.memento_service import SoftRecService, SRSession
        st = SRSession([], {}, {})
        st.env_order, st.current_env = list("ABC"), "C"
        st.raw = {e: [{"observation": "", "action": ""}] for e in st.env_order}
        service = SoftRecService.__new__(SoftRecService)
        service.sessions, service.gist_ad, service.writer_model = {"s": st}, None, "mock"
        service.current_log_steps, service.deep_legend = 10, False

        def write(state, env):
            state.records[env], state.soft_steps[env] = env, 1

        service._write = write
        self.assertEqual(len(service.memory("s")["sr_blocks"]), 2)
        blocks = service.memory("s", probe_envs=list("ABC"))["sr_blocks"]
        self.assertEqual([b["env_label"] for b in blocks], list("ABC"))

    def test_replay_adapter_checkpoint(self):
        import torch
        from memento.adapter import SoftRecAdapter, save_adapter
        table = torch.arange(16).reshape(4, 4).float()
        adapter = SoftRecAdapter(hidden=4, d=4, depth=1, heads=1, verdict_emb=table)
        save_adapter(self.root / "adapter.pt", adapter)
        torch.save({"verdict_emb": table}, self.root / "verdict_emb.pt")
        for name in ("adapter.pt", "verdict_emb.pt"):
            loaded = replay.load_verdict_embeddings(str(self.root / name))
            self.assertTrue(torch.equal(loaded, table))

    def test_interrupted_training(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        pipeline = shutil.copy(SCRIPTS / "memento_pipeline.sh", scripts)
        (scripts / "memento.sh").write_text("""set -eu
echo "$1" >> stages
case "$1" in
  stage1|stage2) file="results/memento_train/${1}_full/compressor.pt" ;;
  adapter) file=results/memento_train/adapter/adapter.pt ;;
  *) exit 0 ;;
esac
mkdir -p "$(dirname "$file")"
echo checkpoint > "$file"
if [ "$1" = "$FAIL" ]; then exit 1; fi
""")
        for fail in ("stage1", "stage2", "adapter", "", ""):
            env = dict(PATH=os.environ["PATH"], TRAIN_GPU="0", FAIL=fail)
            result = subprocess.run(["bash", pipeline], cwd=self.root, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, int(bool(fail)), result.stdout + result.stderr)
        self.assertEqual((self.root / "stages").read_text().splitlines(),
                         "features stage1 stage1 stage2 stage2 oracle extract adapter adapter".split())

        readings = self.root / "work/memento/readings"
        (readings / "old.pt").write_text("stale")
        (self.root / "results/memento_train/stage1_full/compressor.pt").unlink()
        (self.root / "stages").write_text("")
        subprocess.run(["bash", pipeline], cwd=self.root, env=env, capture_output=True, check=True)
        self.assertEqual((self.root / "stages").read_text().splitlines(), ["stage1", "stage2", "extract", "adapter"])
        self.assertFalse((readings / "old.pt").exists())
        self.assertEqual(len(list(readings.parent.glob("readings.previous.*/readings/old.pt"))), 1)


if __name__ == "__main__":
    unittest.main()
