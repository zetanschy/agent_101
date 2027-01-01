# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

SO-ARM101 robot learning: a leader + follower arm, LeRobot and openpi pi0.5 in Docker, and a
calibrated MuJoCo/Isaac twin of the bench. The current project is the cap-to-mug task ("Put the
cap into the red cup"): sim demos → real-arm DAgger/Sirius rounds → benchmarks in sim and on the
arm. [DAGGER.md](DAGGER.md) holds every command of those rounds as run; [README.md](README.md)
covers setup, training and the openpi vs lerobot comparison. The best policy now comes from RL in the
twin, the way two papers do it: [RL_PLAN.md](RL_PLAN.md). Next, it goes on the real arm.

## Two PCs

`nvidia-smi` tells which one you are on. They stay in step through git: push from one, pull on
the other.

| PC | GPU | Used for |
|---|---|---|
| **arm PC** | RTX 3060, 12 GB | everything that touches the arm: calibration (system identification), teleop, recording, DAgger, real-arm benchmarks |
| **training PC** | RTX 5090, 32 GB; no arm or cameras | writing the code, RL and policy training |

- **Calibration happens on the arm PC only.** Its results are two files in git, under
  `sim/real2sim/config/`: `<dataset>.servo.json` (the servos) and `<dataset>.json` (the bench
  and the objects). Commit and push them there, then pull them on the training PC.
- **To identify the servos** (arm PC): `./robot home`, then `./robot sysid-record` (3.4 min of
  motion, table cleared), then `./robot sysid-record --payload G` holding an object of G grams.
  Then `./robot real2sim mujoco sysid-fit --rec A.npz,B.npz`, with `--write` once it says PASS.
  `sim/real2sim/mujoco/sysid.py` explains the motions; `--sim mujoco` rehearses the recorder.
- **Calibrate before training.** A policy, and anything precomputed from the twin, belongs to the
  calibration it was made with. Don't start a long run on a twin that is about to change.
- **On the training PC:** `/home` is nearly full, so datasets, checkpoints and logs go under
  `/mnt/data/checkpoints/agent_101_mjlab`. The login is shared: before stopping a GPU job, find out
  who started it and ask.

## RL the papers' way: OmniReset + SGS

Cap-to-cup is trained with RL the papers' way instead of tuning more rewards. [RL_PLAN.md](RL_PLAN.md)
is the plan: links, status, results and the gate of each phase. Read it before touching the RL task,
and update its status table when a phase ends.

**Where it stands (2027-01-01):** the teacher and the camera student were trained again from nothing, in the
twin with the real gripper speed. The first student, `student1`, had learned a gripper 2.3x too fast and won
**2 of 10 on the real arm**; `student2` won **11 of 20**.

A third teacher (`home_stageD2/model_2400`), again from nothing, ends an episode with the arm home, and its
cap and cup start wherever the arm reaches, also side by side. Its first student, `student3`, won **14 of 20 on
the real arm** (gate: 12), and the arm went home by itself after every win. Its second, `student3_memory`, sees its
last 3 s too (`dagger.py --past 30`) and won **15 of 20**, the best so far, though one more win can be chance.

In all 5 losses of `student3_memory` the cap got away from the gripper, mostly with its open side up: the plastic is
slippery and bends. So a fourth teacher (`grip_stageD/model_2098`) and its student, **`student4`**, were trained from nothing
with slippery bent caps and a late arm (`-Sgs-Dr` now varies them). In that simulator it wins 268 of 300, `student3_memory` 235.

**Next:** `student4` on the real arm (to beat: 15 of 20). Watch for knocked-over cups: on the measured bench, whose cup weighs 5 g,
it knocks over 14 of 300 (`student3_memory`: 2), with a 10 g cup 3.

Scores in the corrected twin:

| | What it sees | Scores |
|---|---|---|
| Third teacher, `Mjlab-CapToMug-So101-Twin-Sgs` (stages A to D, `home_stageD2/model_2400`) | the cap and the cup as points | 300 layouts in mjlab, the arm home: 291, and 295 with every bench different |
| **Student `student3`** (`dagger.py`, 2.6 h) | the two cameras, the joints, its last action | 300 layouts in mjlab, the arm home: **299** with pictures as late as the real ones, 287 with everything varied (`student2`: 299 and 278, never home), **267 with the real table's print in the picture**. Live twin, eval stages 1000–1019: 19 of 20 |
| **Student `student3_memory`** (2.8 h) | the same, and its last 3 s | the same three tests in mjlab: 299, 289 and **296**. Live twin, the same 20 stages: 19 of 20 |
| **Student `student4`** (3 h), from the fourth teacher | the same as `student3_memory` | 300 layouts in mjlab, the arm home: 285 with pictures as late as the real ones, **268 with everything varied the new way** (`student3_memory`: 235), 281 with the real table's print. Live twin, the same 20 stages: 17 of 20 |
| `student2`, from the second teacher | the same | the 100 eval stages: 98 in the live twin |

- **The students' files** are `student2.ts`, `student3.ts`, `student3_memory.ts` and `student4.ts` in the private Hub repo `zetanschy/rl_sgs_student_cap_to_cup`:
  download them into `sim/outputs/mjlab/students/`. The checkpoints are on the training PC only, under `/mnt/data/checkpoints/agent_101_mjlab`
  (`students/`, `logs/so101_cap_to_mug_sgs/`).
- **`eval_student.py` without `--vary` is too strict:** its pictures have no delay, which no real camera does, and
  `student3` then wins only 258 of 300 ([RL_PLAN.md](RL_PLAN.md), Phase 6).
- **On the arm PC:** `./robot sim-eval --policy /workspace/sim/outputs/mjlab/students/student4.ts --episodes 20 --settle 8 --name student4`,
  which the web UI asks for before it loads a student on the arm, then `./robot real-eval`.
- **Both save every student trial's joints** at 30 Hz, beside its video, in the same format: `videos/trial_NNN_joints.csv`
  (when read and sent, position, goal, the student's raw action; `student_policy.save_log`). pi0.5's trials have none.
- **After the drop `student2` holds still over the cup.** Take the cup away before sending the arm home.
  `student3`, `student3_memory` and `student4` go home by themselves: wait until the arm is there before stopping the trial, and give
  `sim-eval` `--settle 8` (its default, 1 s, ends a trial before the way home).

**What it takes from where:**
- **From OmniReset:** many kinds of start state (cap near the goal, in the gripper, near the
  gripper, anywhere), and the arm's identified numbers varied by about ±20%, the gripper's ×0.5 to ×2:
  the teacher's stage D and the student's training have it.
- **From SGS:** one success reward (+100, failure −1, tiny motion penalties); start more often from
  the states that succeed about half the time; a point-cloud teacher, then a DAgger camera student.
- **From the fast port** (`metamorphysics/mmp_sgs_uwlab`, SGS on one RTX 5090): its sampler
  settings, and cheap physics first, accurate physics after. Our own fast simulator may come later
  (Phase 5).
- **From nothing:** no old policy and no person's demonstrations help the training. The start
  states come from the twin's geometry and from a script that does the task, which gives only
  positions, never actions (`cap_to_mug_resets.py`, `scripts/so101_twin/make_starts.py`).

**If the twin changes** (servos, objects, cameras), the start states, the teacher and the student are
all made again, in that order.
**Don't add shaping rewards** (reach, grasp, lift). If learning stalls, look at the start states and the
twin first.

The student is trained and scored from `thirdparty/mjlab`, with
`env -u PYTHONPATH MUJOCO_GL=egl uv run --frozen --no-sync python` before each:

```bash
scripts/so101_twin/dagger.py --teacher <teacher>/model_2400.pt --out <students>/student3 [--past 30]   # 10M decisions, 2.6 h on the 5090; ends by writing student.ts
scripts/so101_twin/eval_student.py --checkpoint <students>/student3/student.pt --out <scores>/student3 --stages 300 [--vary]
```

`success/alone` in W&B is the score to trust: those envs are the student's alone and never trained on.

## How the repo is driven

Everything goes through `./robot <verb>` (bash). It assembles flags from `.env` and runs the
body in the right place, printing the exact command first. `./robot` with no verb lists them all.

- **Config:** `.env` holds ports, arm ids, cameras, `HF_USER`, episode timings. `.env.local`
  (gitignored) holds secrets: `HF_TOKEN`, `WANDB_API_KEY`, `VAST_AI_API_KEY`, and local
  overrides such as `OPENPI_WEBUI_PORT`. Change a port or camera in `.env`, nowhere else.
- **Three Docker stacks:**
  - `docker-compose.yml`: lerobot on the real arm (serial, cameras, X11). Verbs: teleop,
    record, infer, data.
  - `docker-compose.openpi.yml`: the openpi (JAX) image. Verbs: openpi-train, openpi-webui,
    sim-eval, real-eval, dagger, sirius-build. It mounts `~/Downloads/hf_models` as `/checkpoints`.
  - `docker-compose.train.yml`: lerobot training (`./robot train`).
- **Native mode:** `./robot` detects Docker. A box without it, such as Vast.ai, runs natively
  (`ROBOT_MODE=native|docker` forces it), set up by `scripts/openpi/setup_cloud.sh`.
- **`scripts/` is split by who runs it** (see `scripts/README.md`):
  - `robot/`: the lerobot container;
  - `openpi/`: the openpi container or a cloud box;
  - `sim/`: the Isaac conda env;
  - `setup/`: the bare host.

  Nothing there is meant to be run directly.
- **Submodules** (`thirdparty/`):
  - `le101`: the lerobot 0.6.1 fork `zetanschy/le101`. It is mounted live over `/opt/le101`, so
    an edit takes effect without a rebuild. Commit it in the fork and bump the pointer here.
  - `openpi`: fork, at `/opt/openpi`.
  - `mjlab`: the fork `zetanschy/mjlab`, branch `feat/so101-push-t`. Fetch it only when
    needed (`git submodule update --init thirdparty/mjlab`); **never
    `git clone --recursive`**, which also pulls the large Isaac submodules.
  - `sim2real_so101`.
  - `uwlab`: UW-Lab/UWLab, for reading only: the OmniReset and SGS papers' code. `main` is the
    Isaac Lab 3 rewrite; OmniReset's original recipe is on its `isaaclab2` branch.

## Architecture worth knowing before editing

- **Live sim as a robot** (`sim/real2sim/live/`): `server.py` serves a MuJoCo (or Isaac)
  follower over a unix socket. `--sim mujoco` on teleop/record/infer/openpi-webui/sim-eval
  starts it (`sim_up` in `./robot`) and points the lerobot plugin at it.
  - **Domain randomization:** `--sim-dr off|visual|physics|all`. The ranges live in `dr.py`;
    every draw is logged to `sim/outputs/real2sim/live/dr_log.jsonl`.
  - **Layouts are seeded:** `reset(layout, seed)`.
- **Stages:** stage seed S always gives the same cap/mug layout. `webui/eval_stage.py` renders
  it through a separate lockstep sim on `stage.sock`. That is how the sim benchmark, the real
  Eval page and the DAgger placement page show the same stages.
  - **Seeds 1000–1099 are the eval stages. Never collect on them.**
  - DAgger rounds used 5000+, 20000+ and 30000+; the real demos used 50000+.
- **Web UI** (`webui/app.py`, FastAPI):
  - `/`: control panel;
  - `/eval`: real-arm benchmark with operator grading;
  - `/place`: DAgger placement page.

  `openpi_worker.py` is the persistent inference process: RTC, executing 15 of every 50
  actions, about 400 ms per inference on the RTX 3060.
  - `scripts/openpi/sim_eval.py` reuses that same control loop, so sim and real scores are
    comparable.
  - Under `dagger --stages`, app.py runs with `PLACE_ONLY=1`, which serves `/place` only.
- **openpi checkpoints:** config `pi05_soarm101_lora_cap_to_cup` (in
  `thirdparty/openpi/src/openpi/training/config.py`): LoRA, batch 16, 30k steps, degrees units.
  - Norm stats are keyed by dataset repo id. `evaluate.load_policy` falls back to the single set
    a checkpoint carries, so always load through it.
  - `sim-eval` loads openpi or lerobot checkpoints (a Hub id: the lerobot image, `lerobot_chunker.py`).
    `real-eval` loads openpi ones, or lerobot ones under `--lerobot` (the lerobot image, the same
    loop); `--stage-layout organizer` gives the organizer stages, `--sim mujoco` the twin.
- **DAgger / Sirius:**
  - `scripts/openpi/dagger.py` records takeovers with an `intervention` column.
  - `scripts/robot/sirius_build.py` merges demos and rollouts, adding a `demonstration` column.
  - `scripts/openpi/dagger_weights.py` turns the classes into sampling weights:
    - takeovers 50%;
    - the 2 s before each takeover 0;
    - demos at their natural share.
  - `train.sh --sirius` retrains from scratch.

## RL on the digital twin (mjlab)

The cap-to-mug task as an RL environment, `Mjlab-CapToMug-So101-Twin`, in the mjlab fork.

- **Twin entities:** `asset_zoo/robots/so_arm101/twin.py` builds mjlab entities from
  `sim/real2sim` without editing it. The arm is the twin's own MjSpec, taken through
  `build()`'s `spec_hook`.
- **Task:** `tasks/manipulation/config/so101/cap_to_mug_{mdp,cfgs}.py`.
- **Check:** `scripts/so101_twin/check_twin.py` shows the entities equal the twin:
  - every physical parameter is identical;
  - the twin's 6 recorded grasps are reproduced.

**Measured settings** (`twin.RL_*`):
- dt 1/900 s, so 30 substeps per 30 Hz action;
- 20 solver iterations;
- `nconmax` 96, `njmax` 1500.

1/600 s is as stable since the cap and the mug rest on a plane in the table's top face
(`twin._plane_under_objects`: mujoco_warp gives a cylinder on a box a single contact, and it went
NaN); only `Mjlab-CapToMug-So101-Twin-Sgs-Fast` uses it. 1/450 s goes NaN.

**Servo dead time and slew.** These live in the live twin's control path, not in the MjSpec, so
the action term applies them as `OnlineGoals` does. The values come from `twin.servo_goal_path()`
(servo.json: 0.36 frame = 12 ms since 2026-12-30, 1.0 before; 5.29 rad/s):
- training draws 0.36–3 frames per episode (`live/dr.py`);
- play (`eval_teacher.py`, `collect.py`) uses the identified one.

**Servo friction grows with the load** (servo.py, `load_friction`). An MjSpec cannot say that, so
every engine sets `dof_frictionloss` once per 30 Hz frame: the live twin and the replay in their
step loops, mjlab in the `servo_friction` event. Isaac uses a constant at the mean load.

**The servos changed on 2026-12-30** (`mujoco/README.md` section 2). Every score in this file and
every recording made in the twin before that belongs to the old ones: score again before comparing.
Teacher `model_3700` at its own 3 rad/s, on the 100 stages in mjlab: 94 with the old, 84 with the new.

**The gripper's servo changed on 2026-12-31** (`sysid.fit_jaw`, same section): 4.2 → 1.7 rad/s, as the real one.
Every policy trained in the twin before that expects the fast one, and every score here is from before.

**The mug is a new cup since 2026-12-30:** the red party cup, 90.5 mm high, 68.5 mm at the lip,
42 mm at the foot, no handle (`sim/real2sim/red_cup.py`). Its 5 g and 1 mm wall are assumed
(there is no scale): RL training varies the cup from 5 to 18 g.
- Drawn layouts (`random`, the seeded stages, mjlab) use the cup, under the old name "mug". Each stage
  seed keeps its cap and mug positions.
- Recorded episodes (`real:N`, the replays, `check_twin.py replay`) keep the steel mug they were filmed with.
- Every policy, teacher and score below belongs to the old mug. Only the SGS teachers and their students
  are the new cup's.

Teacher 2800 was trained before this: 92/100 without the delay, 61/100 with it.

**Arm speed:** the action now holds the arm to 1 rad/s (`MAX_ARM_SPEED`), the operator's own
speed. The teacher scores below were measured before that, at up to 3 rad/s: to compare with
them, use mjlab `7712cbc`.

`Mjlab-CapToMug-So101-Twin-Points` is the same task with an actor that sees the cap and the mug
as points instead of poses. `Mjlab-CapToMug-So101-Twin-Sgs` is the papers' version of it, **the one
to use** ([RL_PLAN.md](RL_PLAN.md)): it needs the start states in `ckpt/starts/red_cup.pt`. It decides
at 10 Hz, three 30 Hz targets each. `-Sgs-Fast` has the cheap physics, `-Sgs-Dr` a bench of its own per env.

The first, reward-tuned task is the **state teacher**: its actor and critic see privileged sim state,
including finger-cap contact sensors. A two-camera student is distilled from it (see
"Camera dataset and the BC student"). The trained teacher is `zetanschy/mjlab_so101_cap_to_mug_teacher` on the Hub:
`model_3700`, trained with the servo dead time. With the identified 1.0 frame it ends with the
cap in the mug and the arm home in 87.6% of 4096 episodes, with caps lying either side up. Its
model card keeps the run's `params/` and `git/mjlab.diff`. `Wrist_Roll`'s target is held to the
operator's range, so the grip camera stays clear of the table (0% under 2 cm). Three earlier
teachers are kept beside it:
- `previous_no_dead_time/`: `model_2800`, 92.5% without the dead time, 57.6% with it;
- `previous_upright_caps/`: 89.2%, caps always closed side up;
- `previous_unsafe_wrist/`: 94.3%, wrist rolled ~180°.

### On another machine

The twin reads three inputs besides its code. Two are force-tracked under the
gitignored `sim/outputs/`: the CoACD finger pieces (plain git) and the mat look (Git LFS).
The third is the calibration dataset the rest pose comes from, on the Hub; the task
reads it as `episodes.npz`, which `real2sim core extract` builds (needs Docker).

```bash
git pull && git lfs pull                      # needs git-lfs; the look is LFS
git submodule update --init thirdparty/mjlab
(cd thirdparty/mjlab && env -u PYTHONPATH uv sync --frozen)   # mjlab's own venv
D=testingt_real2sim_20260927_152936
huggingface-cli download --repo-type dataset zetanschy/$D \
    --local-dir ~/.cache/huggingface/lerobot/soarm101/$D      # where the twin reads it
./robot real2sim core extract                 # -> sim/outputs/real2sim/$D/episodes.npz
cd thirdparty/mjlab
env -u PYTHONPATH MUJOCO_GL=egl uv run --frozen --no-sync python scripts/so101_twin/check_twin.py static
```

`twin.py` finds the repo as the parent of `thirdparty/mjlab`; set `AGENT101_ROOT` if
mjlab lives elsewhere. Every line of `check_twin.py static` must say `ok`. Do not
regenerate the finger pieces with `./robot real2sim mujoco fingers`: the decomposition
is not reproducible, and the check compares them exactly.

### Training the teacher

Hand the user the command; don't launch it (see Gotchas). In tmux, from
`thirdparty/mjlab`:

```bash
env -u PYTHONPATH MUJOCO_GL=egl uv run --frozen --no-sync train Mjlab-CapToMug-So101-Twin --env.scene.num-envs 4096
```

- **Run settings:** 3000 iterations, a checkpoint every 100, saved to
  `logs/rsl_rl/so101_cap_to_mug_teacher/<date>/`. Logging goes to W&B project `mjlab`.
- **Pick the checkpoint by scoring it, not by the training curve.** The Hub teacher is
  iteration 3700 of a run given `--agent.max-iterations 6000` and stopped at 4300 on a
  plateau. With the 1.0-frame dead time, its checkpoints 2600–4300 scored 83–89% on the
  same 2048 layouts, and the last ones were not the best.
- **Measured on the RTX 3060:**
  - 15.4 s per iteration at 4096 envs;
  - peak GPU memory 11.3 of 12.3 GB, so nothing else may use the GPU;
  - about 13 h for 3000 iterations.
- **Measured on the RTX 5090:** 3.0-4.4 s per iteration at 4096 envs, using about
  12 of 32 GB, so 8192 envs should fit.
- **Watch, in W&B:**
  - `Episode_Reward/reach`, `grasp`, `lift` and `carry` should rise in that order;
  - success is `Episode_Metrics/cap_in_mug` and `Episode_Metrics/cap_in_mug_and_home`
    (the cap placed and the arm back at rest, at the episode's last step);
  - `Episode_Metrics/grip_cam_low` (the camera within 2 cm of the table) should stay ~0;
  - `Sim/nan_env_recoveries` should stay small.
- **Go/no-go:** if `grasp` is still flat at iteration 300–500, stop the run and retune
  the reward stages rather than wait.

### Camera dataset and the BC student

The first camera student, for the old mug, replaced by `student2` above. `collect.py`'s renderer also
draws `dagger.py`'s pictures.

The student sees only what the real arm has: the front and grip RGB frames and the 6
joint positions. It is distilled from the teacher in two steps, from `thirdparty/mjlab`
with `env -u PYTHONPATH MUJOCO_GL=egl uv run --frozen --no-sync python` before each, and
scored in the live twin from the repo root:

```bash
scripts/so101_twin/collect.py --checkpoint <teacher>/model_3700.pt --out ../../sim/outputs/mjlab/cap_to_mug_teacher_dead3700
scripts/so101_twin/student.py --data ../../sim/outputs/mjlab/cap_to_mug_teacher_dead3700 --out ../../sim/outputs/mjlab/students/bc_dead3700.pt
cd ../.. && ./robot sim-eval --policy /workspace/sim/outputs/mjlab/students/bc_dead3700.ts \
    --episodes 100 --name mjlab_student_bc_dead3700_livetwin
```

- **Dataset** (`collect.py`, 25 min on the 3060):
  - 2000 episodes, 869 MB;
  - caps open/closed side up 50/50; action noise 0 / 0.1 / 0.3 per episode, while the
    label stays the teacher's clean action;
  - frames in the live twin's look. The physics runs in mujoco_warp with no cameras; each
    finished episode is re-rendered from its `qpos` by MuJoCo's own renderer on a textured
    copy of the scene, 4x supersampled, with one draw of the twin's `live/dr.py` visual
    randomization. A student trained on warp's flat, shadowless frames scored 13/20 in
    mjlab and 0/20 in the live twin.
- **Student** (`student.py`, 6 min for 30 epochs):
  - a CNN and a linear layer per camera, plus a linear layer on the joints, concatenated
    into an MLP that outputs the teacher's action;
  - writes `<out>.pt` and `<out>.ts`: TorchScript for the CPU with `contract.json` inside
    (joint orders, the action's scale, clip and limits, lerobot <-> URDF units, each
    camera's calibration).
- **Benchmark:** the 100 seeded stages in the live twin through `./robot sim-eval` (57 min).
  `eval_teacher.py` scores teachers and `eval_student.py` dagger.py's students, in the mjlab twin at dt 1/900.
  - `bc_dead3700`: 27/100. Its teacher `model_3700`: 88/100 in mjlab with the dead time.
    pi0.5 (sim_50): 82/100 on the same stages.
  - Its failures are mostly the approach and grasp (cap pushed away, mug knocked over,
    never picked up).
- **Where the student loses, measured** (2026-11-13, the same 100 stages): all of the
  88 → 27 is distillation, none of it the live twin.
  - Teacher `model_3700`: 88 in mjlab, 94 in the live twin (lockstep, its privileged
    observation built by mjlab's own code from the live state).
  - BC on the teacher's own 35-value observation, no images, same shards, recipe and
    split as `bc_dead3700`: 77 in mjlab.
  - `bc_dead3700`: 30 in mjlab (closed loop, on frames rendered as `collect.py` renders
    them), 29 in the live twin in lockstep, 27 through sim-eval's real-time loop.
  - So neither the live twin (p 0.15 for the teacher, 0.66 for the student) nor sim-eval's
    loop latency (29 vs 27, p 0.82) costs anything: a student change can be judged in
    mjlab. Offline cloning costs ~11 points (88 → 77, p 0.04). What the image student
    sees, or how it reads it, costs ~47 (77 → 30; val loss 0.090 vs 0.016).
  - The val loss jump from 0.053 (`bc_2800`) to 0.090 came from the twinlook frames, not
    the dead time: `bc_2800_twinlook` already had 0.091 without it.
  - These checks ran from scratch scripts that are not in the repo.
- **On the arm:** the web UI lists `sim/outputs/mjlab/students/*.ts`, and
  `webui/student_worker.py` runs one on the CPU through `scripts/openpi/student_policy.py`, which
  sends a target every 30 Hz frame and decides as often as the student was trained to. On the real arm it refuses to load a file the live
  twin has not scored (same sha256) at >= 25% over >= 20 trials.
- **Rendering:** mujoco_warp ignores material textures, so `twin.robot_spec()` gives each
  textured material its texture's mean colour; `flat=False` keeps the textures for
  MuJoCo's own renderer.

### Cap-to-organizer teacher

`Mjlab-CapToOrganizer-So101-Twin` (`cap_to_organizer_{mdp,cfgs}.py`) is the organizer
task's state teacher:
- **Task:** put the cap into one of the 12 compartments of the twin's clear organizer.
  The cap is always closed side up, the organizer is drawn as `layouts.organizer` draws
  it, and the target compartment is drawn per episode.
- **What it keeps from cap-to-mug:** the physics, the action (dead time, slew, wrist
  roll), the finger sensors, the reach/grasp/lift/home stages and the PPO.
- **What changes:** the mug's terms become the target compartment's. The observation
  keeps the same 35 values in the same order (rim → target centre at rim height,
  handle → organizer yaw).
- **Success:** `model.organizer_cell` == target, as sim-eval grades it
  (`tests/test_so101_cap_to_organizer.py` checks that the two agree).
- **W&B metrics:** `Episode_Metrics/cap_in_target`, `cap_in_target_and_home` and
  `cap_in_wrong_cell`.
- **Speed:** it steps ~1.75x slower than cap-to-mug (3.9k vs 6.9k env-steps/s at
  4096 envs on the 3060; the organizer's walls rest on the table), so ~5-7 h for 3000
  iterations on the 5090.
- **Not yet adapted:** `eval_teacher.py` and `collect.py` still build cap-to-mug only.

Train it as the cap-to-mug teacher, from `thirdparty/mjlab`:
`env -u PYTHONPATH MUJOCO_GL=egl uv run --frozen --no-sync train Mjlab-CapToOrganizer-So101-Twin --env.scene.num-envs 4096`.

## Common commands

```bash
./robot teleop | record --name N --task "..." --episodes 50     # real arm (add --sim mujoco for the twin)
./robot data list | viz | upload --name N | delete --repo-id U/D --episodes 3,5 | merge --name OUT --from A,B
./robot sysid-record [--payload G]                    # identification motions on the arm -> sim/outputs/real2sim/<ds>/sysid/rec_*.npz
./robot sim-eval --policy /checkpoints/<model> --episodes 100 --name <model>   # -> outputs/sim_eval/<model>/
./robot sim-eval --compare outputs/sim_eval/A outputs/sim_eval/B              # paired sign test (also real_eval dirs)
OPENPI_WEBUI_PORT=8010 ./robot real-eval                                       # http://localhost:8010/eval
OPENPI_WEBUI_PORT=8010 ./robot dagger --stages --stage-seed S --policy /checkpoints/<model> --dataset zetanschy/rollout_X
./robot sirius-build --name SET --demos soarm101/cap_to_mug_dr_50 --rollouts U/R1,U/R2   # then data upload
./robot openpi-train pi05_soarm101_lora_cap_to_cup --exp-name=RUN --data.repo-id=U/D --overwrite
./robot openpi-sirius-train --data.repo-id=U/SET --exp-name=RUN --overwrite
./robot train --dataset U/D --name RUN [--push]       # lerobot; openpi-matched flags in README "openpi vs lerobot"
```

Download a model for evaluation into `~/Downloads/hf_models`, which the containers see as
`/checkpoints`:

```bash
cd ~/Downloads/hf_models && env -u PYTHONPATH uvx --from huggingface_hub hf download zetanschy/<model> \
  --include 'params/*' --include 'assets/*' --include 'agent101_config.json' --include '_CHECKPOINT_METADATA' --local-dir <model>
```

## Tests

There is no single runner. Each suite runs where its code runs:

```bash
bash sim/real2sim/live/run.sh test                    # live sim + domain randomization (mjlab uv env)
bash sim/real2sim/mujoco/run.sh test                  # MuJoCo track: twin, replays, servo identification
bash sim/real2sim/run.sh test [-k name]               # real2sim core (host python3, needs pytest)
docker compose -f docker-compose.openpi.yml run --rm -T openpi python scripts/openpi/dagger_weights_test.py
docker compose -f docker-compose.openpi.yml run --rm -T openpi python scripts/openpi/dagger_test.py
python3 scripts/robot/sysid_record_test.py            # the recorder's stops, on a fake arm
./robot dagger-save-test                              # DAgger dataset write/reopen, no arm or GPU
docker compose -f docker-compose.train.yml run --rm -T -w /opt/le101 train python -m pytest -q tests/<file>   # le101
```

The `scripts/**/*_test.py` files run themselves; they have their own `main`. The repo's
`.venv`, which VS Code activates, shadows `python3` and has no pytest. Drop it from `PATH` before
running `sim/real2sim/run.sh test`. The system Python's MuJoCo 3.6 is too new for
`sim/real2sim/live` tests; use their runner.

## Gotchas

- **Ports:** 8001 and 8002 are held by Omniverse Nucleus (`omni-thumbnails`). Set
  `OPENPI_WEBUI_PORT=8010` (or 8011) for openpi-webui, real-eval and dagger.
- **ROS `PYTHONPATH` breaks `uv`/`uvx`.** Prefix them with `env -u PYTHONPATH`.
- **The arm PC's GPU has 12 GB.** A loaded web UI holds about 7.9 GB and the follower's serial
  port, so stop it before `dagger`/`sim-eval`. If inference is slow, check `nvidia-smi` for
  other projects' jobs and ask before killing them.
- **Hugging Face namespaces:** datasets built here land under `soarm101/` (`HF_USER`);
  `./robot data upload` pushes them to the login namespace `zetanschy/`. Rollouts keep the name
  passed to `--dataset`.
- **`outputs/` is partly root-owned** (the containers run as root).
- **Don't launch training yourself: hand over the command.** Long runs happen on the training
  PC (push the repo and the dataset, give the commands) or on Vast.ai through the
  `vast-train` skill (search, confirm with the user, then launch).
- **Git:** commit with the configured identity, `zetanschy <janssv.200604@gmail.com>`, never
  the session email. The training PC clones `main`, so push before handing over commands.
