# RL plan: put the cap into the red cup, with OmniReset + SGS on one RTX 5090

What we are about to try, why, and what each phase must reach before the next one starts.
[CLAUDE.md](CLAUDE.md) has the short version and the commands. The code and some lines here still say
"mug": since 2026-12-30 that is the red party cup.

**Sources**

| Name here | What it is |
|---|---|
| **OmniReset** | *Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning*, [arXiv 2603.15789](https://arxiv.org/abs/2603.15789), [site](https://omnireset.github.io) |
| **SGS** | *A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL for Robot Control*, [arXiv 2610.12465](https://arxiv.org/abs/2610.12465), [site](https://sgs-rl.github.io) |
| **Fast port** | [mmp_sgs_uwlab](https://github.com/metamorphysics/mmp_sgs_uwlab): SGS made to train on one RTX 5090. Not a submodule; its ideas are used, not its code |
| Papers' code | `thirdparty/uwlab`, for reading |

**Status** (update it when a phase ends)

| Phase | State on 2026-12-30 |
|---|---|
| 0. Get ready: both repos in step | done |
| 1. Make the twin match the bench | done: servos identified, new cup measured, cap's size settled. Nothing here can weigh the cup and the cap, so training varies their weights. **The twin is frozen** (this repo at `13a7bc5`, mjlab at `13e6b6a`) |
| 2. Build the task | **next, on the training PC** |
| 3 to 7 | not started |

## Context

**Goal.** Train the cap-to-cup policy the way the papers do, on one RTX 5090, then run it on the real SO-101, learning system identification (sysid) along the way.

**Why change.** The old teacher scored 88/100 in sim with the steel mug, but it needed 15 hand-tuned reward terms, a penalty schedule and several failed runs, and with the new cup it is down to about half. The papers replace that with **good start states and one simple reward**. The old teacher stays as the score to beat and as a testing tool.

**The second problem.** Our camera student scores 27–30/100. SGS saw the same: on peg insertion the student got 55% from a teacher that sees object poses, and 98% from one that sees a point cloud and treats equivalent orientations alike. So we take the paper's teacher and student too.

**Why the fast port matters.** The papers use 64K+ envs on several GPUs. [mmp_sgs_uwlab](https://github.com/metamorphysics/mmp_sgs_uwlab) trained SGS nut threading on **one 5090 in 18.7 min instead of 124 h on 4×L40S**, from two things:

| Gain | From | For us |
|---|---|---|
| ~19× fewer samples | better start states, sharper sampler, small updates | **use now**, needs no new simulator |
| ~21× faster simulation | cheap physics first, and a custom CUDA simulator | cheap physics now; our own fast simulator after the first run |

**How long on our 5090** (teacher training, if we need as many updates as the port: 3,000 + 1,250)

| Setup | Time |
|---|---|
| Neither gain | 11–17 days |
| **First gain only** | **14–21 h** |
| First gain + cheap physics in stage A, if it runs 2× faster | 9–14 h |

Based on 12–18 s per update of 131K steps, worked out from the old task's measured speed. The real-arm variation (stage D) adds 3–5 h. The new task's speed is measured in Phase 3. Nut threading is harder than ours, so we may need fewer updates. Memory: 4,096 envs use about 12 of 32 GB, so 8,192 should fit when nothing else uses the GPU.

## What the twin says about the new cup

Measured on 2026-12-30 with the identified servos.

**The old teachers knock it over.** 300 seeded layouts each, cap in the cup for 1 s:

| Old teacher | Steel mug, 300 g | Cup, 5 g (assumed) | Same cup, 20 g |
|---|---|---|---|
| `model_3700`, 3 rad/s | 81% | 55% | 69% |
| 1 rad/s teacher (2026-11-13, `model_3900`) | 84% | 51% | 65% |

- **The cup's weight decides much of the score,** and it is not known. Its two assumed numbers disagree: a 1 mm wall would weigh 15–18 g, and 5 g would need a 0.3 mm wall. So the twin keeps 5 g, the hardest case, and stage D varies it from 5 to 18 g.
- **The fingers do not fit inside once they open.** Opened 15 mm wider than the cap, they touch the cup unless the cap's centre is at least 5–20 mm above the rim. Closed on the cap they fit to about 2 cm below it. The old teachers let go near the mug's floor; here the cap must be let go at the rim.
- **Dropping it from there is forgiving:** let go 5–30 mm above the rim and up to 25 mm off centre, the cap lands inside at least 92% of the time. At 30 mm off, 17–50%.
- **The thin wall holds in the simulator:** a cap thrown at it from outside at up to 2 m/s never went through, and the cup stands still when nothing touches it.
- **Known flaw, not from the cup:** the physics blows up about once per 24,000 steps (1% of 10 s episodes; once per 30,000 with the steel mug) and that episode restarts. Look for the cause in Phase 3, before the long run.

## The method, applied to our task

**What comes from where**

| Piece | OmniReset | SGS | Fast port |
|---|---|---|---|
| Varying the arm ±20% around its identified numbers | **used** (the identification itself follows Newton's SO-101 recipe) | builds on it | – |
| Start-state families | **used** (four) | three of the four | **adds demonstrated** |
| Reward | small distance rewards + success | **success only: used** | same as SGS |
| Which start to pick | all equally often | **the ones at ~50% success: used** | **its settings: used** |
| Teacher → camera student | sees object poses | **sees a point cloud: used** | – |

**1. One reward, copied from SGS with its weights.** Nothing about reaching, grasping or lifting.

| Term | Weight |
|---|---|
| Success: cap inside the cup and no finger touching it (ends the episode) | +100 |
| Failure: cup tipped, cap out of reach, or abnormal joint speed (ends the episode) | −1 |
| Action size / action change / joint speed | −1e-5 / −1e-4 / −1e-4 |

Going home is no longer learned: a scripted move does it after the drop.

**2. Start states, computed once offline.** 32,768 states, in five families:

| Family | Cap | Arm |
|---|---|---|
| Near goal | over the cup, from 2 cm below the rim to 3 cm above it | gripper closed on it: open, it would touch the cup |
| Held | in the gripper, in the air | random poses |
| Near object | on the table | gripper around it, random offset and opening |
| Anywhere | on the table, normal layouts | random poses, including the real rest pose |
| **Demonstrated** (from the port) | moments along a full solution | same moment |

- **First four:** sample arm joints, compute where the gripper is, and put the cap (and cup, for near goal) there. This avoids inverse kinematics, awkward on a 5-joint arm. Keep only states that stay put in the sim, with no overlap and no start that already counts as success.
- **Demonstrated:** the port says pick-ups were "never" learned without these. The old teachers can record them in the twin: they still succeed about half the time with the cup, and only the successes are kept. **Only positions are used, never the actions.** For a new task, a few teleop episodes in the twin would do the same job. One run without this family will show whether we need it.

**3. The SGS sampler, with the port's settings.** It remembers how often each start ends in success and starts more often from those near 50%. Memory 16 episodes instead of 100, κ=3, T=1, 3% uniform, because on one GPU each state is visited only about 100–150 times in 12 h.

**4. Decisions at 10 Hz, as the paper.** The arm still gets a smooth 30 Hz target stream in between. Longer steps explore further, the paper's weights and discount (0.99) apply unchanged, and the camera student gets three times longer to think.

**5. Teacher and student as in SGS.** A point-cloud teacher (the `Points` task has this), then a camera student trained with DAgger: the student drives, the teacher corrects.

**What stays different:** joint-target steps instead of Cartesian torque control, because our servos only take positions (the paper's Franka runs also use joint control). **Still task-specific:** the success test, the grasp point, the start-state ranges and the safety limits (1 rad/s, wrist range).

## Order of work

**Two PCs**, kept in step through git:

| PC | Does |
|---|---|
| **Arm PC** (RTX 3060, 12 GB; arm and cameras plugged in) | Phase 1: record, fit, check the grasps. Phase 7: real arm |
| **Training PC** (RTX 5090, 32 GB; no arm) | All the code, Phases 2 to 6 |

The fit runs on the CPU, so the 3060 is no limit. Its result is one small file already in git (`…servo.json`), with the measured sizes and weights in the twin's config next to it: push from the arm PC, pull on the training PC.

**Measure the real bench → freeze the twin → make start states → train → camera student → real arm.** A training run costs most of a day and the start states are computed for one exact twin, so the twin comes first. The training code can be written meanwhile, but no long run starts before the twin is frozen.

## Phase 1: make the twin match the bench (system identification)

We are not starting from zero: the twin exists, with its cameras calibrated and its servos fitted once. This phase measures what was guessed and refits the servos on motions made for it.

**We do it the Newton way** ([its SO-101 recipe](https://github.com/newton-physics/newton-calibration/blob/main/docs/calibration/recipes/actuator.md)), with our own code in our own twin; that repo is not installed. Play several kinds of motion on the real arm, replay them in many simulated arms with different numbers, and keep the numbers that move most like the real one.
- **Stiffness and damping are fitted too.** They sit hidden inside the servo. OmniReset skips them because it wrote its arm's controller. The torque limit is not fitted, because no safe motion reaches it: it is set from the measured supply voltage.
- **Several motions, not one chirp.** With a chirp alone, a stiff servo with more friction can look like a soft one with less.
- **Scored on motions kept aside,** never on the ones it was fitted to.

From OmniReset we take what comes after: training varies the fitted numbers by about ±20%.

**1a. Measure the objects** (by hand: a kitchen scale, a caliper and a phone level). These go into the twin's [config](sim/real2sim/config/testingt_real2sim_20260927_152936.json):

| What | In the twin now |
|---|---|
| Cap weight | 2.5 g, assumed; 1.5–3 g from its size and the plastic. Varied in stage D |
| Cap diameter | **settled:** 29.3 mm, fitted from the cameras and the gripper (±0.85 mm); by hand it measures 30 mm, within that error |
| Cap height | 13.9 mm, fitted the same way, ±2.3 mm |
| Cup weight | 5 g, assumed; 5–18 g from its size and the plastic. Varied in stage D |
| Cup height, lip, upper and foot diameter | **measured:** 90.5, 68.5, 63 and 42 mm ([red_cup.py](sim/real2sim/red_cup.py)). The 1 mm wall is a guess |
| Friction of cap on mat, cap on finger plastic, mug on mat | handbook values. Tilt the surface until it slides: friction = tan(angle) |

**1b. Record our arm.** The fit in use comes from 46 s of ordinary teleop. [sysid_record.py](scripts/robot/sysid_record.py), run as `./robot sysid-record`: goals at 30 Hz, positions, load and voltage read as fast as the bus allows. The voltage sets the torque limit: 4.8 V, measured.

| Motion | Reveals |
|---|---|
| Steps | delay |
| Slow back-and-forth | friction, backlash |
| Holds against gravity, empty and with a weighed object | stiffness |
| Chirp (0.25 to 3 Hz, small enough to respect the speed cap) and multisine | damping, armature |
| Gripper open/close | jaw servo (its grip force still comes from the calibration dataset's squeezes) |
| Random waypoints, loaded hold, teleop episode 2 | kept aside to score the fit |

**Safety:** each motion is first played in the twin and refused if it touches the table; speed is capped; it stops on large tracking error or a hot servo. It runs on the arm PC, with a person at the power switch.

**1c. Fit** (on the arm PC, CPU only) with [sysid.py](sim/real2sim/mujoco/sysid.py), run as `./robot real2sim mujoco sysid-fit`: it starts from several guesses, and any number the guesses disagree on keeps its old value. We do not copy NVIDIA's numbers: their shoulder-lift stiffness is 47.8 N·m/rad, yet their tutorial scales it by 0.22 (about 10.5) to match their own arm. Ours is 8.04.

**Done 2026-12-30** ([numbers](sim/real2sim/mujoco/README.md)): waypoints 0.60° → 0.44°, teleop episode 2 0.64° → 0.67°. Dry friction turned out to grow with the load. The weighed-object run was skipped, and the jaw keeps its old numbers.

**1d. Check a real grasp.** Done with the new servos: the recorded real picks end as before. The twin is frozen on that.

**1e. Lesson page:** real-vs-sim plots of this arm, to learn from.

**Gate:** the new servo numbers beat the old ones on the held-out motions and are not worse on teleop episode 2 (now 0.27 / 1.24 / 0.85 / 0.45 / 0.32° for the five arm joints; OmniReset transferred with under 2°), and the recorded grasps still work.

## Phase 2: build the paper task in mjlab (code can start during Phase 1)

- **New `cap_to_mug_resets.py`** beside [cap_to_mug_mdp.py](thirdparty/mjlab/src/mjlab/tasks/manipulation/config/so101/cap_to_mug_mdp.py): the families, the check, the saved bank and the sampler. Ports UWLab's `beta_sampling_probs` and `reset_accumulator` (`thirdparty/uwlab`, `nist/mdp/events.py`, BSD-3, credited). Reuses `sample_layouts`, `GRASP_POINT`, `cap_in_mug`, `fingers_on_cap`, `mug_tipped` and `cap_lost`.
- **New task `Mjlab-CapToMug-So101-Twin-Sgs`** in [cap_to_mug_cfgs.py](thirdparty/mjlab/src/mjlab/tasks/manipulation/config/so101/cap_to_mug_cfgs.py), built from `so101_cap_to_mug_points_env_cfg` with rewards, curriculum, terminations and resets replaced. 10 s episodes: the recorded ones average 5.4 s.
- **`IntegratedJointPositionAction`:** take the start state's saved target (today it always resets to the rest pose, so a mid-task start would jerk away), and spread each 10 Hz step over three 30 Hz targets.
- **Start states are generated only in the frozen twin.** The demonstrated ones are re-recorded there by the old teacher, because the old recordings have the steel mug and the old servos.
- **Look before training:** the user sees images of each family first.

## Phase 3: baseline and fast settings (short tests, no training)

**Baseline.** Changing the twin makes old scores incomparable, so the old teachers, the existing students and pi0.5 are scored again on the 100 eval stages of the frozen twin. With the cup at 5 g, expect 51–55% from the old teachers.

**Fast settings,** one measured change at a time, as the port did:

1. **How many envs:** memory and steps/s at 4,096, 8,192, 12,288 and 16,384. The port gained 2.3× from more envs with shorter rollouts at the same update size.
2. **Cheap physics that is still honest.** Candidates: fewer solver iterations, fewer substeps with softer contacts, simpler finger shapes, looking for contacts every fourth substep instead of every one (as UWLab does), a cap with more rotational inertia (not more weight).
   - **The test:** the old teacher plays the same starts in cheap and accurate physics. Keep a setting only if the score stays within 10 points and nothing goes NaN. The port dropped a setting that turned 58% into 22%.
   - Known limit: the twin goes NaN at 1/600 s with its current contacts, so coarser steps need the softer ones.
3. **Where the time goes.** Only if learning takes more than 20% of it, switch on 16-bit networks, which rsl_rl already supports.

## Phase 4: train the teacher in stages (the user launches; Claude hands over the commands)

| Stage | Physics | Exploration (entropy) | Ends when |
|---|---|---|---|
| A | cheap | high, 6e-3 | the hardest original family reaches 70% |
| B | accurate twin | high, 6e-3 | about 750 updates |
| C | accurate twin | low, 1e-3 | about 500 updates |
| D | accurate twin, varied per episode around the measured values | low, 1e-3 | about 1,000 updates (3–5 h) |

All stages use 131K steps per update, action noise kept between 0.1 and 10, and the paper's network and learning rate (512-256-128-64, 1e-4). The port's fifth stage is skipped: it took 37% of the time for no clear gain.

Stage D is what makes it ready for the real arm: stiffness, torque limit, damping, friction, masses and joint offset vary, using mjlab's `envs/mdp/dr` functions. Ranges start from [live/dr.py](sim/real2sim/live/dr.py) and shrink where Phase 1 measured the value. The two unknown weights get their full range: cup 5–18 g, cap 1.5–3 g. OmniReset uses ±20% around its identified arm.

**Stop points in stage A** (times at today's speed). Success should rise near goal first, then held, near object, anywhere.

| After | Expect | If not |
|---|---|---|
| 300 updates (1–1.5 h) | near goal clearly rising | stop: bug in starts, success test or action |
| 1,000 (3–5 h) | held rising | check the grasps in those states |
| 3,000 (10–15 h) | picks up from the table | more demonstrated states; then a bigger rented GPU through `vast-train`, after the user confirms the price |

**Not tried, because the port found it hurt or did nothing:** distance shaping (made the policy timid), zero gravity first, copying the demonstrations' actions, low entropy from the start, large updates from the start.

**Gate:** at least 85/100 on the eval stages, from rest, in the accurate twin, and 80% with the variation on. That twin has the last word, never the cheap physics.

## Phase 5: a fast simulator for this one scene (after the first run)

**Why:** our simulator does about 7,400–11,000 steps/s and the port's about 980,000. That is why we need hours and it needs minutes. A simulator written only for this arm, cap and cup closes most of that gap. The likely result is minutes to about an hour per run, which is a guess until measured.

**When:** once the Phase 4 teacher passes its gate. That proves the start states and reward, and gives us a policy to check the new simulator with. Phases 6 and 7 do not wait for it.

**How,** following the port's own steps:
1. Read every constant from the running twin, not from documentation.
2. Write the physics for this scene (6 joints, cap, cup, table, fingers) and compare single steps with the twin until they agree.
3. Play the Phase 4 teacher from the same starts in both. Where the results differ, the physics differs. This found nearly all of the port's mistakes; one of them dropped a policy from 77–92% to 6%.
4. Only then make it fast, one measured change at a time.
5. Train there, score in the twin. **The twin keeps the last word.**

**Gate before training in it:** the teacher's score within 3 points of the twin's over 2,048 episodes. It gets its own short plan first.

## Phase 6: camera student, the SGS way

- **Network:** one ResNet-18 per camera (front and grip), plus joints, gripper pose and previous action. While training it also predicts the cap and cup positions, as UWLab's code does. First time it on the CPU, where it must hold 10 Hz.
- **Data:** the student drives half of the envs and the teacher labels every step. Changes go in [collect.py](thirdparty/mjlab/scripts/so101_twin/collect.py), [student.py](thirdparty/mjlab/scripts/so101_twin/student.py), and in [student_policy.py](scripts/openpi/student_policy.py) and [student_worker.py](webui/student_worker.py) for the 10 Hz decisions.
- **One difference from the paper:** we work in rounds (collect, train, score) with our existing renderer, instead of rendering every training step on the GPU. Students trained on the GPU renderer's flat frames scored 0/20 in the live twin.

**Gate:** at least 70/100 with `./robot sim-eval` in the live twin. Below 50 after three rounds, stop and look at the failures.

## Phase 7: real arm

Supervised runs from the web UI at 1 rad/s, then 20 trials with `./robot real-eval` on the same stages. The policy has no "done" signal, so the operator or a timeout ends the run and the arm goes home by script.

**Gate:** at least 12/20. If it falls far short, replay the real commands in the twin: joints disagree → back to Phase 1; joints agree but it misses → cameras or look.

## Verification

- **Bank:** a test that reloads every state, runs it briefly and finds nothing moving, overlapping or already successful, plus a count per family. Demonstrated states are exempt from "nothing moving".
- **Action:** a held cap stays held for 1 s when the policy does nothing; three 30 Hz targets add up to one 10 Hz step.
- **Sampler:** same probabilities as UWLab's function on the same inputs; success is credited to the right state.
- **Short run** (64 envs, a few updates): no NaNs, and every reward term matches a hand calculation.
- **Cheap vs accurate physics:** the same policy from the same starts in both, after stage A as well as in Phase 3.
- **Sysid:** a recording made in the sim with known numbers is reproduced by the fit; `sysid-record` is rehearsed with `--sim mujoco`.
- **Frozen twin:** `check_twin.py static` all `ok`, the recorded grasps still reproduced, and `bash sim/real2sim/live/run.sh test`.
- **End to end:** the 100-stage score against the old teacher, `bc_dead3700` and pi0.5, all in the frozen twin, with `--compare`. Seeds 1000–1099 are never used for training or collection.

## Not in this plan

A separate learning rate for the critic (about +1 point in the port), and a move to Isaac Lab.
