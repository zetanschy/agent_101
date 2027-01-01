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

| Phase | State on 2027-01-01 |
|---|---|
| 0. Get ready: both repos in step | done |
| 1. Make the twin match the bench | done: servos identified, new cup measured, cap's size settled. Nothing here can weigh the cup and the cap, so training varies their weights. **Corrected on 2026-12-31:** the gripper closed 2.3x too fast (4.2 rad/s, really 1.85). Frozen again with that |
| 2. Build the task | done (2026-12-30): start states, reward, sampler, 10 Hz action, in `Mjlab-CapToMug-So101-Twin-Sgs` |
| 3. Baseline and fast settings | done (2026-12-30): **16,384 envs × 8 steps, as the fast port**, in 9.6 GB |
| 4. Train the teacher | **fourth one done** (2027-01-01), from nothing: as the third (the arm home at the end, the cap and the cup wherever the arm reaches), for caps that slip and bend. `grip_stageD/model_2098`: 265 of 300 layouts with every bench different, where the third wins 223; 272 on the measured bench, where the third won 291 |
| 5. Our own fast simulator | not started |
| 6. Camera student | **`student4`** (2027-01-01), from the fourth teacher, with 3 s of memory: 268 of 300 layouts with every bench and look different, where `student3_memory` wins 235. On the measured bench 285 to 296, and 17 of 20 in the live twin: it knocks over more 5 g cups. Before it, **two from the third teacher** (2026-12-31), from nothing. Without memory, `students/student3`: done, **299 of 300 layouts in mjlab with pictures as late as the real ones** (`student2` too), the arm home every time, and **19 of 20 in the live twin**. With 3 s of memory (`dagger.py --past 30`), `students/student3_memory`: done, **level with it in those tests, and better with the real table's print in the picture** (296 to 267), and **19 of 20 in the live twin** too |
| 7. Real arm | `student1` **2 of 10**, because of the gripper; `student2` **11 of 20**; `student3` **14 of 20**; `student3_memory` **15 of 20** (gate: 12). Both bring the arm home by themselves after every win. **What is left is the grasp:** the cap slips out of the closing gripper (Phase 7). `student4` is trained for that, and not yet on the arm |

## Context

**Goal.** Train the cap-to-cup policy the way the papers do, on one RTX 5090, then run it on the real SO-101, learning system identification (sysid) along the way.

**Why change.** The old teacher scored 88/100 in sim with the steel mug, but it needed 15 hand-tuned reward terms, a penalty schedule and several failed runs, and with the new cup it is down to about half. The papers replace that with **good start states and one simple reward**. The old teacher stays only as the score to beat: the new one starts from nothing, with no help from an old policy or from demonstrations.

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

**Measured on the new task (2026-12-30), per update of 131K steps, learning included:** 6.0 s with fast physics at 16,384 envs, with SGS's batch size, in 9.6 GB. Accurate physics is not measured at that size: about 8 s, from its speed at 8,192. That makes the 3,000 + 1,250 updates about 8 h, and stage D 2–3 h more. The first updates of an untrained policy were timed; a policy that grasps may run slower. Nut threading is harder than ours, so we may need fewer updates.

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
- **The blow-ups, solved in Phase 3** (they were not the cup's fault): the GPU engine makes one contact between a round object and the table's box, where MuJoCo makes up to 5. Caps at rest wobbled, and a cap on its edge could get a sideways push and turn the step into NaN. In mjlab the cap and the cup now rest on a plane in the table's top face; the arm keeps the box. Blow-ups went from 1 in 15,000 decisions to about 1 in 500,000. The live twin runs on MuJoCo's own engine and never had this.

## The method, applied to our task

**What comes from where**

| Piece | OmniReset | SGS | Fast port |
|---|---|---|---|
| Varying the arm ±20% around its identified numbers | **used** (the identification itself follows Newton's SO-101 recipe) | builds on it | – |
| Start-state families | **used** (four) | three of the four | **adds scripted ones: used** since the second run |
| Reward | small distance rewards + success | **success only: used** | same as SGS |
| Which start to pick | all equally often | **the ones at ~50% success: used** | **its settings: used** |
| Teacher → camera student | sees object poses | **sees a point cloud: used** | – |

**1. One reward, copied from SGS with its weights.** Nothing about reaching, grasping or lifting.

| Term | Weight |
|---|---|
| Success: cap inside the cup, no finger touching it, and the arm back at rest (ends the episode, 15 s at most) | +100 |
| Failure: cup tipped, cap out of reach, or abnormal joint speed (ends the episode) | −1 |
| Action size / action change / joint speed | −1e-5 / −1e-4 / −1e-4 |

The way home is part of the task since the third teacher: on the real arm a scripted move home knocked the cup over after 3 of 11 wins. In stage A only, each start is judged on its own part: at home if it began with the cap in the cup, else as soon as the cap is in it.

**2. Start states, computed once offline.** 32,768 states, in six equal families, made from the twin's geometry and a script:

| Family | Cap | Arm |
|---|---|---|
| Home | in the cup | half just over the cup, its hand open; half on its way, any part of the line from a random pose to rest |
| Near goal | over the cup, from 2 cm below the rim to 3 cm above it | gripper closed on it: open, it would touch the cup |
| Held | in the gripper, in the air; in half, the cup is 0–15 cm away | random poses |
| Near object | on the table | a quarter closed on it; the rest open, spread evenly from around it to about 12 cm away |
| Anywhere | on the table: half anywhere, a quarter beside the cup, a quarter under the arm | random poses; a quarter at rest |
| Scripted | moments of a script's successful runs | the same moment, every phase as likely |

- **How:** draw random joints, solve the shoulder for the height wanted, and put the cap (and cup, for near goal) where the fingers are; the 5-joint arm has no ordinary inverse kinematics. Hold the state still for 1 s and keep it only if nothing moved, nothing overlaps and it is not already solved, which is OmniReset's check.
- **Where the cap and the cup go:** anywhere the arm reaches (42 cm) in the front camera's view, since the third teacher. Before, that was 42% of the cap's reach and 22% of the cup's, and never closer than 10 cm to each other; now 95% and 91%, down to touching (`ckpt/starts/where_cap_and_cup_start_new.png`). The eval stages are as they were.
- **No old policy and no person's demonstrations, but a script.** The first run (stage A, 2026-12-30, 421 updates) had only the first four families. It solved nearly every start with the cap already gripped (94–99%) and almost none where it had to pick it up (2% with the gripper open, 0% from anywhere): 69% within 1 cm of the grasp, 16% at 1.5–2 cm, 0% beyond 3 cm, the same at updates 200 and 300. Only 1% of the bank was within 2 cm with the gripper open. So **near** is now spread evenly by distance, and a fifth family, **scripted**, takes moments of a script that does the task (over the cap, down, close, carry, let go), every phase as likely. The port says pick-ups were "never" learned without this. Only positions are used, never the script's actions.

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

**Done 2026-12-30** ([numbers](sim/real2sim/mujoco/README.md)): waypoints 0.60° → 0.44°, teleop episode 2 0.64° → 0.67°. Dry friction turned out to grow with the load. The weighed-object run was skipped.

**The gripper, 2026-12-31:** it had kept its teleop numbers and closed 2.3x too fast. `sysid-fit` now fits it too, from the same recording: 4.2° → 0.50° on free opening and closing.

**1d. Check a real grasp.** Done with the new servos: the recorded real picks end as before. The twin is frozen on that.

**1e. Lesson page:** real-vs-sim plots of this arm, to learn from.

**Gate:** the new servo numbers beat the old ones on the held-out motions and are not worse on teleop episode 2 (now 0.27 / 1.24 / 0.85 / 0.45 / 0.32° for the five arm joints; OmniReset transferred with under 2°), and the recorded grasps still work.

## Phase 2: build the paper task in mjlab (code can start during Phase 1)

- **Start states, done:** [cap_to_mug_resets.py](thirdparty/mjlab/src/mjlab/tasks/manipulation/config/so101/cap_to_mug_resets.py) has the four families and the check, and uses UWLab's `StateBuffer` straight from `thirdparty/uwlab`. [make_starts.py](thirdparty/mjlab/scripts/so101_twin/make_starts.py) makes the bank and a picture of each family, and drops arm poses that touch the arm's own base or the wall behind it, which the sim cannot see (the sysid recorder's check). Made in 7 min on the training PC: `/mnt/data/checkpoints/agent_101_mjlab/starts/red_cup.pt`, 8,192 of each family. Loaded again and held for 0.5 s, 99.8–99.9% of held, near and anywhere are still valid. In 13% of near goal a finger brushes the cup, which moves in only 0.3%. From near goal, opening the jaw alone solves 99%.
- **The sampler, done** (`start_from_bank`, same file): UWLab's `SuccessMonitor`, used the same way, and its `beta_sampling_probs` and `reset_accumulator` ported (`nist/mdp/events.py`, BSD-3, credited), because that file needs Isaac Lab. It refuses a bank made for another twin, and logs `SGS/success_rate/<family>` and `SGS/share/<family>`.
- **The task `Mjlab-CapToMug-So101-Twin-Sgs`, done,** in [cap_to_mug_cfgs.py](thirdparty/mjlab/src/mjlab/tasks/manipulation/config/so101/cap_to_mug_cfgs.py), built from `so101_cap_to_mug_points_env_cfg` with rewards, curriculum, terminations and resets replaced. 10 s episodes: the recorded ones average 5.4 s.
- **`IntegratedJointPositionAction`:** starts from the state's saved servo targets, and spreads each 10 Hz step over three 30 Hz targets (done). One 10 Hz step moves the arm exactly as three 30 Hz ones.
- **Where learning can start:** with random actions from the bank, 59% of the near-goal episodes that ended were successes, 2% of held, 0% of near object and anywhere. Blow-ups: 7 in 266,240 decisions.
- **Start states are generated only in the frozen twin.** If the twin changes, make them again.
- **Look before training:** the user sees images of each family first.

## Phase 3: baseline and fast settings (short tests, no training)

**Baseline.** The score to beat, with the cup at 5 g: 51–55% for the old teachers. The existing students and pi0.5 can be scored on the 100 eval stages of the frozen twin later; training does not need it.

**Blow-ups, done** (2026-12-30): see above. On the fixed table the old teachers score 56% and 54% of 300 layouts (55% and 51% before, within noise), so the score to beat stands. The six recorded grasps, each in 256 copies with the cap shifted ~1 mm:

| Engine and step | Lifted, episodes 0 A / 1 A, B, C / 2 A, B |
|---|---|
| MuJoCo, 1/1800 s (the live twin) | 100 / 100, 100, 100 / 100, 100% |
| MuJoCo, 1/900 s (the training step) | 97 / 100, 100, 100 / 86, 86% |
| GPU, 1/900 s, old table | 100 / 100, 78, 52 / 100, 94%, half of episode 1 NaN |
| GPU, 1/900 s, fixed table | 65 / 100, 100, 100 / 100, 94% |

Known gap: grasp 0 A. At 1/1800 s the GPU lifts it 98% of the time; more solver iterations do not help.

**Fast settings,** one measured change at a time, as the port did:

1. **How many envs:** 2,048 envs give 6,100 decisions/s, 4,096 give 10,400, 8,192 give 15,400 (accurate physics). The task keeps 1/2 of the contacts and 2/3 of the constraint rows it reserved before, so 8,192 envs take about 10 GB instead of 19. **Then 16,384 fit in 6.5 GB:** most of the memory was scratch space for 48 convex collisions per env, and at most 2.4 happen, so 8 are kept (`nccdmax`). Learning with SGS's batch needed about 17 GB more; the PointNet now works through it in pieces, 4.5 GB or less. Fast physics: 8,192 envs give 20,500 decisions/s, 16,384 give 28,500, 24,576 give 31,300. By that slope 65,536 envs need about 24 GB plus learning: only with the whole GPU, barely, and with little speed left to gain.
2. **Cheap physics: 20 substeps instead of 30,** 1.4× as fast, in `Mjlab-CapToMug-So101-Twin-Sgs-Fast`. Once the cap and the cup rest on the plane, 1/600 s is as stable as 1/900 s.

   | Test | 30 substeps | 20 substeps |
   |---|---|---|
   | Recorded grasps lifted, average of six | 93% | 94% |
   | Old teachers (3 rad/s, 1 rad/s), 300 layouts | 56%, 54% | 51%, 54% |
   | From over the cup, opening the jaw alone solves / tips the cup | 99% / 0% | 97% / 3% |
   | Start states still valid | 91% over the cup, 99.9% the rest | 91%, 99.7% |

   Rejected: 15 substeps and 10 solver iterations (2–5% of some grasps go NaN). No gain: another broadphase, fewer collision iterations, no islands.
3. **Where the time goes:** 95% of a simulation step is physics, and learning is about 11% of an update, so 16-bit networks are not needed.

## Phase 4: train the teacher in stages (the user launches; Claude hands over the commands)

| Stage | Physics | Exploration (entropy) | Ends when |
|---|---|---|---|
| A | cheap (`-Sgs-Fast`) | high, 6e-3 | the hardest original family reaches 70% |
| B | accurate twin | high, 6e-3 | about 750 updates |
| C | accurate twin | low, 1e-3 | about 500 updates |
| D | accurate twin, every simulation its own bench (`-Sgs-Dr`) | low, 1e-3 | about 300 updates; the first teacher skipped it |

All stages use 131K steps per update, action noise kept between 0.1 and 2 (the arm's speed limit), and the paper's network and learning rate (512-256-128-64, 1e-4). The port's fifth stage is skipped: it took 37% of the time for no clear gain.

Stage D is what makes it ready for the real arm. Each of the 16,384 simulations draws its own bench once (`_variation` in `cap_to_mug_cfgs.py`, with mjlab's `envs/mdp/dr`):
- **±20% around the identified numbers,** as OmniReset: servo stiffness, damping, friction, armature.
- **The gripper's stiffness and damping ×0.5 to ×2,** as OmniReset, since 2026-12-31: its top speed then goes from 0.9 to 3.2 rad/s (the real one: 1.85).
- **The ranges of [live/dr.py](sim/real2sim/live/dr.py)** for the rest: torque limit ±15%, joint reading error ±1°, friction of the fingers, cap, cup and table ±30%.
- **The two unknown weights in full:** cup 5–18 g, cap 1.5–3 g.
- **Since 2027-01-01, what the real trials showed (Phase 7):** friction between finger and cap 0.08–0.3 (it was 0.4 ±30%), the cap's open end bent in 0–6°, and the arm answering 0.36–5 frames late (it was 0.36–3).
- **Not varied:** the sizes of the cap (its height is known to ±2.3 mm) and the cup, the table's height, and the servos' dead zone.

**The third teacher** (2026-12-31): home is the end, and the starts are wider. Starts of `anywhere`, no exploration noise, accurate physics; a win is the cap in the cup, the cup standing and the arm home.

| Cap's distance from the cup's centre | A, update 700 | B, 1200 | C, 1400 |
|---|---|---|---|
| 4–7 cm, nearly touching | 58% | 85% | – |
| 7–10 cm | 75% | 93% | – |
| over 15 cm | 91–95% | 95–96% | 97% (over 10 cm) |
| all | 84% | 94% | 95% |

- **The eval stages and 200 more, C final (1700):** 297 of 300 with the arm home, 99 of the 100 stages. With every bench different: 257 of 300, 29 of the losses never picked the cap up. That is what stage D is for.
- **Stage D, and 200 updates more (D2).** The last two columns are 2,048 `anywhere` starts, every bench different:

  | | Same bench, 300 | Every bench different, 300 | `anywhere` | the slowest fifth of the grippers |
  |---|---|---|---|---|
  | C, final (1699) | 297 | 257 | 81% | 45% |
  | D, final (2198) | 290 | 288 | 91.5% | 85% |
  | D2, 2300 | 295 | 290 | 91% | 84% |
  | **D2, 2400, the one in use** | 291 | **295** | 91% | 84% |
  | The second teacher (the drop is enough) | 297 | 298 | – | – |

  D was worth it: it learned the slow grippers. D2 was hardly: its gain on the 300 is within chance, so it was stopped at 2400 of 2698.
- **What is left** is mostly the cup knocked over on the way to a cap right beside it. The edge of the reach is not the problem: 92% at 39–42 cm.

**The fourth teacher** (2027-01-01, `grip_stageD/model_2098`): from nothing again, for caps that slip. Same start states, same rewards. A 900 updates, then straight to `-Sgs-Dr`: 500 updates at high entropy and 700 at low, no stage C. 5 h in all. With every bench different, the new way, 300 layouts:

| | Won | Cap off the table | Cup knocked over |
|---|---|---|---|
| Third teacher (`home_stageD2/model_2400`) | 223 | 40 | 10 |
| B, final (1399) | 254 | 28 | 11 |
| D, 1800 | 269 | 16 | 7 |
| **D, final (2098), the one in use** | **265** | **15** | 12 |

About 4 in 100 of these benches cannot be won by gripping: the cap bends more than its friction can hold.

**Its weakness is a light cup.** On the measured bench (a 5 g cup) it wins 272 of 300 and knocks over 27 cups; the third teacher won 291. It never trained on that bench alone with accurate physics, as stage C did. If the real cup turns out that light, add stage C back.

**The third teacher, its early stops:**
- **Three runs were stopped early,** for two holes in the start states and the rule. Neither was fixed with a reward:
  - No `home` start was within 0.6 rad of rest, so nothing was ever won. They now lie all along the way.
  - With the whole task asked of every start, the way home was learned first, and by then the jaw opened at once in every state (+5, the limit is 2): `held` won 1.5% at update 300. More `held` starts near the cup did not change that. Judging each start on its own part in stage A did: 82% at update 200.

**Results of the second teacher** (2026-12-31, the real gripper speed; 512 layouts from rest, the arm still after the drop)

| | C | D | D2 |
|---|---|---|---|
| Same bench | – | 511 | 510 |
| Every bench different, the gripper ×0.5 to ×2 | 488 | 502 | – |
| Inside `dagger.py`, every bench different | – | 90.8% | **96.6%** |

- **D2 repairs a mismatch, `student1` had it too:** `dagger.py` cuts the teacher's actions at the speed limit, and the teacher, which sees its last action, had never seen a cut one. The task now cuts that observation (`cap_to_mug_cfgs.py`), and D2 is 200 more updates of D with it.
- **What is left:** mostly the cup tipping within 0.5 s of the drop. Training ends the moment the cap lands, so nothing teaches a gentle release.

**Results of the first teacher** (2026-12-30, accurate physics, the gripper 2.3x too fast)

| | A, update 500 | B, update 1000 | C, final | C, final, every bench different |
|---|---|---|---|---|
| Arm in a random pose, exploration noise on | 86% | 96% | 96% | 97% |
| Arm at rest, exploration noise on | 93% | 98% | 97% | 98% |
| 100 eval stages: the cap dropped in the cup | – | 99 | 100 | 100 |
| 100 eval stages: it stays in for 1 s, the arm still after the drop | – | 100 | **100** | **100** |
| 100 eval stages: the same, the policy still driving | – | 85 | – | – |

- **The fast physics did not flatter the policy:** stage A's last checkpoint does slightly better in the accurate one (anywhere 82% → 86%, at rest 89% → 93%).
- **After the drop the policy must stop.** Its episodes ended there, so what it does next is untrained and tips the cup. A script takes over, and the real arm needs a way to notice the drop.
- **The unknown weights hardly matter:** 96–98% from the table over the whole range of everything that varies.
- **The old teachers** kept the cap in the cup in 51–55% of the same 300 layouts; this one in 82–93% while still driving (stage B), and 100% when it stops.

**Stop points in stage A** (times at today's speed). Success should rise near goal first, then held, near object, anywhere.

| After | Expect | If not |
|---|---|---|
| 300 updates (1–1.5 h) | near goal clearly rising | stop: bug in starts, success test or action |
| 1,000 (3–5 h) | held rising | check the grasps in those states |
| 3,000 (10–15 h) | picks up from the table | more scripted starts; then a bigger rented GPU through `vast-train`, after the user confirms the price |

**What the first runs taught** (2026-12-30, the same 2,246 starts with the cap on the table and the gripper open, 0–7 cm away)

| Run | What changed | Won at update 300 |
|---|---|---|
| `stageA` | four families of starts, the old task's action unit | 3.5% |
| `stageA2` | even spread by distance and scripted starts | 4.4% (the same at 600) |
| `stageA3` | an action of 1 turns a joint 0.05 rad per decision, not 0.15; noise at most 2 | **82%** |

The action unit was the blocker. The arm's speed limit cut an action at 0.67, so the starting noise of 1 ran half the joints at full speed, and with nothing to hold it back the noise grew to 5. Copying a paper's noise settings means matching its action unit too. `stageA3` also has the new starts, so how much they add on their own was not tested.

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

[dagger.py](thirdparty/mjlab/scripts/so101_twin/dagger.py) trains it from nothing (its docstring has the command).

- **DAgger, as SGS and UWLab:** the student drives half of the envs and the teacher the other half; every decision is labelled with what the teacher would have done. A 16th of the envs are the student's alone and never trained on: `success/alone` in W&B is the score to trust.
- **Network:** one ResNet-18 per camera (front 224×168, grip 160×120) from ImageNet's weights, plus the joint readings and the last action. While training it also tells, from the pictures alone, where the cap and the cup are, as UWLab's.
- **Pictures:** the live twin's look, by MuJoCo's own renderer in 8 processes, drawn at every decision. Students trained on the GPU renderer's flat frames scored 0/20 in the live twin.
- **What varies:** the bench of `-Sgs-Dr` (servos, frictions, weights, encoder offsets), one per env; the lights, colours and camera mounts per episode; exposure, blur, noise and zoom per picture. `ckpt/students/what_the_student_sees.png` shows them next to real frames.
- **Once home** the label is to hold still, so the student learns to stop, which the teacher never did. (`student1` and `student2`: after the drop.)
- **Memory** (`--past 30`): the student also reads what its eyes and joints told it in the last 3 s, through a GRU. Everything else is the same, to compare the two.
- **Results of `student4`** (2027-01-01, `--past 30`, 10M decisions, 3 h; 300 layouts in mjlab), beside `student3_memory` in the same, new simulator:

  | | `student3_memory` | `student4` |
  |---|---|---|
  | **Every bench and look different** (slippery bent caps, late arm) | 235 | **268** |
  | of those, caps with the open side up (144) | 95 | **116** |
  | cap off the table / cup knocked over | 41 / 7 | **17 / 5** |
  | **The cap as on the arm** (friction 0.1, bent 5°; arm 0.36 to 6 frames late) | 154 | **218** |
  | of those, caps with the open side up (144) | 28 | **74** |
  | Measured bench, pictures as late as the real ones | **296** | 285 |
  | The same, with the real table's print | **296** | 281 |

  - **The gains are real** (sign test: p = 0.0004 and p < 0.0001). So is the loss on the measured bench (p = 0.01).
  - **That loss is the light cup:** 14 of the 15 are the cup knocked over, which its teacher does too. With a 10 g cup it wins 294, with 18 g 295. Less friction does not change it (285 at 0.2).
  - **The first squeeze of an open-side-up cap is still the weak point.** In the "as on the arm" row it holds in 90 of 144 (`student3_memory`: 62 of 136), and at the identified delay in 14 of 27 (13 of 27). The rest of the gain is the cap staying on the table after a slip: 41 went off it, against 86.
  - **Live twin: 17 of 20** (stages 1000–1019, `--settle 8`; 19 for the two before it). All 3 lost are the cup knocked over (1001, 1004, 1005): its cup weighs 5 g too.
  - The "as on the arm" row, the late pictures, the print and the cup's weight are scratch scripts, not in the repo.
- **Results of `student3` and `student3_memory`** (2026-12-31, 10M decisions each, 2.6 and 2.8 h; 300 layouts in mjlab, 20 s per try). `student2` was scored again beside it, with today's looks:

  | | `student2` | `student3` | `student3_memory` |
  |---|---|---|---|
  | Every bench and look different | 278 | 287 | **289** |
  | of those, the arm home | 0 | 287 | **289** |
  | cup knocked over | 13 | 5 | **2** |
  | Same bench, pictures as late as the real ones (eval stages) | 299 (100) | 299 (100) | 299 (99) |
  | **The same, with the real table's print over the front picture** | **297** | 267 | **296** |
  | Same bench, pictures with no delay at all | 278 | 258 | not scored |
  | Real first pictures of the 20 trials: cup misplaced, typically (over 40 mm) | 15 mm (0) | 57 mm (14) | 36 mm (8) |

  - **Memory's gain in the first rows is chance** (289 to 287). While training it was better from "cap anywhere" (90% to 86%).
  - **The real table misplaces the cup for `student3`:** the faint green rings printed at the front picture's bottom left, and the glare at the top right. The twin's table has nearly the same print, as sharp, so what exactly differs is not known; its training puts cups there too, so it may take them for one. Painted out of the real pictures, the error is 22 mm for `student3` and 19 mm for the one with memory (the rings alone do it there), as in the simulator. The colour of the table and the video's compression change nothing. In the simulator with the real print, `student3` knocks over 28 cups of 300. On the arm it knocked over 3 of 20 (Phase 7); whether the print caused any of them is not checked. All of this is from `student2`'s trial pictures, and `student3`'s own were about 30% darker, which may help it: 20% darker, its cup error is 42 mm, not 57.
  - **For the next student:** vary the table's own print and glare in `looks.py` (moved, stronger, weaker, other rings), not only its brightness and tint. These checks are scratch scripts, not in the repo.
  - **With no delay it knocks the cup over** (32 of its 42 losses), and a second run gave 258 again. No real camera is that fast: 2.3 (front) and 1.4 (grip) frames were measured. It trained on 0 to 3 frames, so none is the edge of what it knows, and the same bench also has the lightest cup (5 g). Changing only one of these mends it: 292 with a 10 g cup, 290 with varied looks and delays, 284 with a varied bench.
  - **On the measured bench they are level,** and that `student2` won 11 of 20 on the arm: this test cannot tell which is better there.
  - **So `eval_student.py` without `--vary` is too strict:** its pictures have no delay. The late row and these three come from a scratch script, not in the repo.
  - **`student3` in the live twin: 19 of 20** (2026-12-31, eval stages 1000–1019, `sim-eval --settle 8`, so that the way home counts), the arm home in all 20. In the lost one (1000) the cap was in the cup and the arm home, then the cup jumped off the table with nothing touching it: a fault of the simulator, cause unknown. In 1003 the cup lies on its side with the cap in it, and counts as won.
  - **`student3_memory` in the live twin: 19 of 20** (2027-01-01, the same stages and settings), the arm home and the cup standing after every win. The lost one (1005) is its own: the arm swings low on its way to the cap and hits the cup.
  - **No student finds the cap well in the real first pictures:** 23 to 26 mm off for all three, 10 to 17 in the simulator. Still open.
- **Results of `student2`** (2026-12-31, 10M decisions, 20 s per try; `students/scores/student2*`). Both columns have the real gripper speed:

  | | `student1` | `student2` |
  |---|---|---|
  | Same bench, 300 layouts | 2 (eval stages 0) | 278 (eval stages 93) |
  | Every bench and look different, 300 layouts | 24 (eval stages 13) | 288 (eval stages 95) |
  | Pictures like the real ones, and as late; the eval stages | 42 | **100** |
  | Live twin, the eval stages | 0 of 10 | **98** |

  - **21 of its 22 failures on the same bench are the cup knocked over at the drop,** the teacher's own weakness; so are both in the live twin.
  - **The delay helps, the look costs nothing:** 100 with late pictures only, 97 with the real look only, 93 with neither. Its training pictures were 0 to 3 frames late, so none late is the edge of what it knows.
  - "Like the real ones": the cables, the cream arm, the darker table and the white cup of the 10 real trials, 2.3 (front) and 1.4 (grip) frames late. It is a scratch test, not in the repo.
  - **In the 10 trials' real pictures it places the cap no better than `student1`:** 6.3 mm off against 5.1.
- **What is new in `student2`'s training:** random textures and colours for the table, the arm, the cap and the cup, and cables ([looks.py](thirdparty/mjlab/scripts/so101_twin/looks.py)); pictures up to 3 frames late, drawn per episode.
- **A first `student2` was lost at 7.75M** to one training step that was not finite, cause unknown. `dagger.py` now skips such a step, and never saves a broken network over a good one.
- **Results of `student1`,** with the gripper 2.3x too fast ([eval_student.py](thirdparty/mjlab/scripts/so101_twin/eval_student.py), 10M decisions, the student driving for the whole 20 s; `students/scores/`):

  | | Same bench | Every bench and look different | Black pictures |
  |---|---|---|---|
  | 300 layouts from rest | 293 | 294 | – |
  | the first 100, the eval stages | 96 | 99 | 0 (at 8.7M) |

  At 8.7M it was 293 and 292 (eval stages 98 and 100), and all failures but one (seed 1188) were on other stages: mostly chance, not hard stages. In every success the cap was still in the cup at the end.
- **The run stopped once at 9.1M** on a number that was not finite, just after the env had reset a broken simulation. `sane` keeps such numbers from the networks; how it got past the reset is not known. It went on from the save at 8.7M.
- **Speed:** about 1,070 decisions/s with 1,024 envs, in 21 GB of GPU memory and 12 GB of RAM.
- **In the live twin: 100/100**, median 3.6 s, on the measured bench without variation (`students/scores/live/student1`). `dagger.py` writes `student.ts` (on the Hub, private: `zetanschy/rl_sgs_student_cap_to_cup`), which [student_policy.py](scripts/openpi/student_policy.py) runs: 10 decisions a second, three 30 Hz targets each. A decision takes 11 ms on the training PC's CPU; the arm PC's is not measured.
- **Without Docker** (the training PC has none of the images): `sim/real2sim/live/run.sh serve`, then `sim_eval.py` in a Python with lerobot's requirements and `PYTHONPATH=sim:sim/real2sim/lerobot_plugin:thirdparty/le101/src`, `ROBOT_TYPE=real2sim`, `ROBOT_PORT=<sim.sock>`.

**Gate:** at least 70/100 with `./robot sim-eval` in the live twin. Below 50, stop and look at the failures.

## Phase 7: real arm

**First try (2026-12-31, `student1`): 2 of 10** on seeds 1000–1009, 7 of the 8 failures "never picked up" (videos on the Hub, private: `zetanschy/sgs_rl_student_cap_to_cup_1it`). The cause is the gripper's speed, tested on the same 10 stages in the live twin:

| Gripper in the twin | Won |
|---|---|
| as it was trained with, 4.2 rad/s | 10 |
| as the real one | 0 |
| as the real one, and the policy waits while the gripper travels | 8 |

On the arm the wait won 2 of 4. It was only a test and is not in the code: the next student learns the real speed. The wrist camera had not moved. **After the drop the page sends the arm home by itself, which can knock the cup over** (1 of the 2 wins; 2 of 8 in the twin).

**Second try (2026-12-31, `student2`): 11 of 20** on seeds 1000–1019 (`zetanschy/sgs_rl_student_cap_to_cup_2it`, private). The 9 it lost, from the videos:

| What happened | Trials |
|---|---|
| Missed the grasp, pushed the cap away or under the arm, and lost sight of it | 4 |
| Dropped the cap beside the cup, then knocked the cup over trying again | 3 |
| Hit the cup on the way | 1 |
| Dragged the cap near the base and never closed on it | 1 |

- **The cup was also knocked over after 4 of the 11 wins,** 3 of them by the scripted move home.
- **Cups within 20 cm of the base** were knocked over by the policy in 5 of 7 trials, and in none of the other 13. In the twin: 3 of 60. Not explained yet; the Eval page would have to save the joint angles.
- **It places the cap 24 mm off in the real first pictures,** 10 mm in the twin's. Most of it is the camera on the gripper: grey with a white light, where the twin's is plain black. `looks.py` now varies its colour and often adds a light; whether that is enough shows after the next training.

**Third try (2027-01-01, `student3`): 14 of 20** on the same stages (`zetanschy/sgs_rl_student_cap_to_cup_3it`, private). It won 8 stages that `student2` lost, and lost 5 that `student2` won: with 20 trials the difference can still be chance (sign test, p = 0.58). The 6 it lost, from the videos:

| What happened | Trials |
|---|---|
| Knocked the cup over with the cap in the gripper | 2 (5, 17) |
| Knocked the cup over while reaching for the cap beside it | 1 (15) |
| The cap slipped out of the closing gripper and off the table; in 12 it had first been dropped at the cup's edge | 2 (12, 16) |
| The gripper stayed half open around the cap and never closed | 1 (11) |

- **The way home works:** after all 14 wins the arm was home by itself and the cup standing.
- **The slipping is not only in the failures:** in many of the wins the first grasp slipped too, and the policy tried again. Not explained yet.
- **Cups within about 20 cm of the base** were knocked over in 1 of 7 trials (`student2`: 5 of 7), and in 2 of the other 13.
- **The front pictures were about 30% darker** than in `student2`'s trials. `student3_memory`'s were as dark.

**Fourth try (2027-01-01, `student3_memory`): 15 of 20** on the same stages (`zetanschy/sgs_rl_student_cap_to_cup_4it`, private). It won 4 stages that `student3` lost, and lost 3 that it won (sign test, p = 1.00); against `student2`, 7 and 3 (p = 0.34). So 20 trials do not show that memory helps. In all 5 it lost, the cap got away from the gripper:

| What happened | Trials |
|---|---|
| The cap slipped out of the closing gripper; in the end it went off the table | 3 (8, 11, 16) |
| The cap slipped out on the way to the cup; the arm went after it and the cup fell over | 1 (7) |
| The cap came out just before it was over the cup and fell beside it | 1 (1) |

- **The cup was not knocked over before the cap was lost in any trial** (`student3`: 3, `student2`: 4). In trial 13 it rocked hard after the drop and came back up.
- **The grasp is what is left.** Where the pictures show it best (8 and 11), the fingertips close on the cap and it shoots out within 0.1 to 0.2 s. It costs time in many wins too. Why: see below.
- **Caps with the open side up may be harder:** 17 of 30 won over the last three students, against 23 of 30 with the closed side up. That can still be chance (p = 0.17).

**Why the cap slips** (2027-01-01, the 20 videos of `student3_memory`, measured):

- **The first squeeze held in 6 of 20 trials;** in the simulator of that day, nearly always. By the side that is up it won 9 of 10 with the closed side, 6 of 10 with the open one.
- **A squeeze holds when the cap is centred** between the fingers (16 of 21) and fails when it is not (1 of 22). In the lost ones the gripper reaches the cap, then goes about 1 cm too far while the finger closes.
- **The open side up slips because the plastic bends:** the finger pushes the rim in, the wall becomes a cone, and the cap shoots out. In the twin, friction 0.1 and 5° of bend lose the first grasp about as often as the arm does, and only with the open side up.
- **The 1 cm too far is not explained.** In the twin an arm 4 to 6 frames late does it, but then the first squeeze also comes later than the real one. Not the cause: joint offsets of 2–3°, moved or zoomed cameras, the table's friction, pictures up to 3 frames late. Those trials kept no joint positions, which could tell; since `student4` every trial saves them (`videos/trial_NNN_joints.csv`).

`student4` is trained with all of it varied: slippery plastic, bent caps, a late arm.

Supervised runs from the web UI at 1 rad/s, then 20 trials with `./robot real-eval` on the same stages. The policy has no "done" signal, so the operator or a timeout ends the run.

**Gate:** at least 12/20. If it falls far short, replay the real commands in the twin: joints disagree → back to Phase 1; joints agree but it misses → cameras or look.

## Verification

- **Bank:** a test that reloads every state, runs it briefly and finds nothing moving, overlapping or already successful, plus a count per family.
- **Action:** a held cap stays held for 1 s when the policy does nothing; three 30 Hz targets add up to one 10 Hz step.
- **Sampler:** same probabilities as UWLab's function on the same inputs; success is credited to the right state.
- **Short run** (64 envs, a few updates): no NaNs, and every reward term matches a hand calculation.
- **Cheap vs accurate physics:** the same policy from the same starts in both, after stage A as well as in Phase 3.
- **Sysid:** a recording made in the sim with known numbers is reproduced by the fit; `sysid-record` is rehearsed with `--sim mujoco`.
- **Frozen twin:** `check_twin.py static` all `ok`, the recorded grasps still reproduced, and `bash sim/real2sim/live/run.sh test`.
- **End to end:** the 100-stage score against pi0.5 and the old teacher, in the frozen twin, with `--compare`. Seeds 1000–1099 are never used for training or collection.

## Not in this plan

A separate learning rate for the critic (about +1 point in the port), and a move to Isaac Lab.
