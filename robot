#!/usr/bin/env bash
# Single entrypoint. Runs lerobot commands inside the docker container with
# all serial/camera/GPU/X11 passthrough already wired up in docker-compose.yml.
set -euo pipefail
cd "$(dirname "$0")"

DC="docker compose"
RUN="$DC run --rm lerobot"

# Where are we? Vast.ai instances are containers and cannot nest Docker, so the same
# command has to run natively there and through compose everywhere else. Detected
# rather than remembered; override with ROBOT_MODE=native|docker when detection is
# wrong (e.g. a box with a broken daemon you want to bypass).
if [ -n "${ROBOT_MODE:-}" ]; then
  MODE="$ROBOT_MODE"
elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  MODE=docker
else
  MODE=native
fi

# Commands that need the robot itself (serial/cameras/X11) only work through compose;
# training and checks run either way.
needs_docker() {
  [ "$MODE" = docker ] && return 0
  echo "'$1' needs Docker (serial/camera/X11 passthrough), but this box has none." >&2
  echo "On a Vast-style container use the training commands, which run natively." >&2
  exit 1
}

# Run natively when there is no Docker, else inside the given compose runner.
native_or() {           # native_or <runner-fn> <cmd...>
  local runner="$1"; shift
  if [ "$MODE" = native ]; then "$@"; else "$runner" "$@"; fi
}

# Let the container's X clients talk to the host display (best effort).
grant_display() { command -v xhost >/dev/null 2>&1 && xhost +local:root >/dev/null 2>&1 || true; }

# Run a command in the GPU-only training compose: no serial devices, cameras or
# X11, so this works on a machine with a GPU and no arms attached. Secrets come
# from .env.local via env_file; an exported value wins because `run -e` overrides it.
train_run() {
  local envargs=()
  for v in HF_TOKEN WANDB_API_KEY; do
    if [ -n "${!v:-}" ]; then envargs+=(-e "$v=${!v}"); fi
  done
  $DC -f docker-compose.train.yml run --rm "${envargs[@]}" train "$@"
}

# Same, for the openpi (JAX) image: GPU only, no serial/camera devices.
openpi_run() {
  local envargs=()
  for v in HF_TOKEN WANDB_API_KEY; do
    if [ -n "${!v:-}" ]; then envargs+=(-e "$v=${!v}"); fi
  done
  $DC -f docker-compose.openpi.yml run --rm "${envargs[@]}" openpi-train "$@"
}

# --sim mujoco|isaac on teleop / record / infer / infer-remote / openpi-eval / webui /
# openpi-webui: the same
# command against the live sim instead of the arm (sim/real2sim/live). The sim runs
# natively in its engine's interpreter; the command runs in Docker exactly as it does
# for the arm, with ROBOT_TYPE=real2sim and ROBOT_PORT = the sim's socket, which the
# real2sim lerobot plugin (sim/real2sim/lerobot_plugin) answers. The leader stays real,
# on its serial port in the container.
#   --sim-layout real:N|random[:K]|organizer|screw_jar   where the objects start (default random:1: one cap,
#                                    placed afresh at every reset; random = 1-3 caps; organizer =
#                                    the compartment organizer and one cap, no mug; screw_jar =
#                                    the cream jar, held to the table, and its screw lid)
#   --sim-viewer                     the engine's 3D window (R / Reset = new layout)
#   --sim-dr off|visual|physics|all  domain randomization (MuJoCo): lighting, colours, camera
#                                    mounts, servo, friction, masses drawn afresh with every new
#                                    layout, i.e. every recorded episode (sim/real2sim/live/dr.py)
#   --sim-clock auto|realtime|lockstep  auto (default): realtime for mujoco (the servo keeps
#                                    running between commands, as on the bench), lockstep for
#                                    isaac (0.19x real time: one step per command, so every
#                                    recorded frame is exactly 1/30 s of sim)
SIM_ENV=(); SIM_ENGINE=""; SIM_PID=""; REST=(); SIM_DR=off
sim_up() {             # sim_up "$@": REST = the args without the --sim* flags
  REST=(); SIM_ENGINE=""
  local layout=random:1 clock=auto extra=() live=sim/outputs/real2sim/live t=0 limit=90
  while [ $# -gt 0 ]; do
    case "$1" in
      --sim) SIM_ENGINE="$2"; shift 2 ;;
      --sim=*) SIM_ENGINE="${1#*=}"; shift ;;
      --sim-layout) layout="$2"; shift 2 ;;
      --sim-clock) clock="$2"; shift 2 ;;
      --sim-viewer) extra+=(--viewer); shift ;;
      --sim-seed) extra+=(--seed "$2"); shift 2 ;;
      --sim-dr) SIM_DR="$2"; [ "$2" != off ] && extra+=(--dr "$2"); shift 2 ;;
      *) REST+=("$1"); shift ;;
    esac
  done
  [ -z "$SIM_ENGINE" ] && return 0
  case "$SIM_ENGINE" in mujoco|isaac) ;; *) echo "--sim $SIM_ENGINE: expected mujoco or isaac" >&2; exit 2 ;; esac
  mkdir -p "$live"
  if bash sim/real2sim/live/run.sh ping >/dev/null 2>&1; then
    echo "a live sim is already serving $live/sim.sock -- using it:"
    [ "$SIM_DR" != off ] && echo "  NOTE: --sim-dr $SIM_DR is ignored; that sim keeps the randomization it was started with" >&2
  else
    grant_display
    echo "starting the $SIM_ENGINE sim ($layout, $clock clock; log $live/server.log) ..."
    # its own process group, so stopping it also stops the interpreter under uv / sim.sh
    setsid bash sim/real2sim/live/run.sh serve --engine "$SIM_ENGINE" --layout "$layout" --clock "$clock" \
      "${extra[@]}" > "$live/server.log" 2>&1 &
    SIM_PID=$!
    trap sim_down EXIT INT TERM
    [ "$SIM_ENGINE" = isaac ] && limit=600  # Kit boot + shader cache, and it may wait for the GPU lock
    until bash sim/real2sim/live/run.sh ping >/dev/null 2>&1; do
      if ! kill -0 "$SIM_PID" 2>/dev/null || [ "$t" -ge "$limit" ]; then
        echo "the sim did not come up. Its log:" >&2; tail -25 "$live/server.log" >&2; exit 1
      fi
      sleep 1; t=$((t + 1))
    done
  fi
  bash sim/real2sim/live/run.sh ping
  SIM_ENV=(-e ROBOT_TYPE=real2sim -e "ROBOT_PORT=/workspace/$live/sim.sock"
           -e PYTHONPATH=/workspace/sim:/workspace/sim/real2sim/lerobot_plugin)
}
# The Eval page's stage renderer (real-eval): a MuJoCo sim of its own that only draws
# where to place the cap and mug for each seeded stage. Lockstep, so it is idle unless
# asked, and on a socket of its own, so it never collides with a --sim session.
STAGE_PID=""; STAGE_SOCK="sim/outputs/real2sim/live/stage.sock"
stage_up() {
  local t=0
  if bash sim/real2sim/live/run.sh ping --socket "$PWD/$STAGE_SOCK" >/dev/null 2>&1; then
    echo "the stage renderer is already serving $STAGE_SOCK -- using it"; return 0
  fi
  echo "starting the stage renderer (MuJoCo, lockstep; log sim/outputs/real2sim/live/stage.log) ..."
  mkdir -p sim/outputs/real2sim/live
  setsid bash sim/real2sim/live/run.sh serve --engine mujoco --clock lockstep --socket "$PWD/$STAGE_SOCK" \
    > sim/outputs/real2sim/live/stage.log 2>&1 &
  STAGE_PID=$!
  trap 'stage_down; sim_down' EXIT INT TERM
  until bash sim/real2sim/live/run.sh ping --socket "$PWD/$STAGE_SOCK" >/dev/null 2>&1; do
    if ! kill -0 "$STAGE_PID" 2>/dev/null || [ "$t" -ge 90 ]; then
      echo "the stage renderer did not come up:" >&2; tail -20 sim/outputs/real2sim/live/stage.log >&2; exit 1
    fi
    sleep 1; t=$((t + 1))
  done
}
stage_down() {
  [ -z "$STAGE_PID" ] && return 0
  kill -TERM -- "-$STAGE_PID" 2>/dev/null || kill -TERM "$STAGE_PID" 2>/dev/null || true
  for _ in $(seq 1 15); do pgrep -g "$STAGE_PID" >/dev/null 2>&1 || break; sleep 1; done
  pgrep -g "$STAGE_PID" >/dev/null 2>&1 && kill -KILL -- "-$STAGE_PID" 2>/dev/null || true
  STAGE_PID=""
}
sim_down() {
  [ -z "$SIM_PID" ] && return 0
  kill -TERM -- "-$SIM_PID" 2>/dev/null || kill -TERM "$SIM_PID" 2>/dev/null || true
  # wait for the whole group, not just its leader: flock exits on the signal at once, while
  # Kit takes a few seconds to let go of the GPU (and with it the GPU lock)
  for _ in $(seq 1 30); do pgrep -g "$SIM_PID" >/dev/null 2>&1 || break; sleep 1; done
  if pgrep -g "$SIM_PID" >/dev/null 2>&1; then kill -KILL -- "-$SIM_PID" 2>/dev/null || true; fi
  SIM_PID=""
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  build|setup)  # one command for every box: build the image, or install natively
             if [ "$MODE" = native ]; then
               case "${1:-}" in
                 --openpi|openpi) bash ./scripts/openpi/setup_cloud.sh ;;
                 *)               bash ./scripts/setup/setup_cloud.sh ;;
               esac
             else $DC build "$@"; fi ;;
  pull)      $DC pull "$@" ;;
  stop|kill) # force-stop any running lerobot containers (escape hatch for a wedged run)
             ids=$(docker ps -q --filter ancestor=agent101/lerobot)
             [ -n "$ids" ] && docker kill $ids && echo "stopped." || echo "nothing running." ;;
  doctor)    bash ./scripts/setup/doctor.sh "$@" ;;   # host-side pre-flight: cameras + USB health
  shell|bash) needs_docker shell; grant_display; $RUN bash "$@" ;;
  teleop) needs_docker teleop;    grant_display; sim_up "$@"
          $DC run --rm "${SIM_ENV[@]}" lerobot ./scripts/robot/teleop.sh "${REST[@]}" ;;
  record) needs_docker record;    grant_display; sim_up "$@"
          # a sim dataset is never filed under a real one's name: --name N -> sim_<engine>_N
          if [ -n "$SIM_ENGINE" ]; then
            for i in "${!REST[@]}"; do
              # ... and a randomized one says so: sim_<engine>_dr_N
              [ "${REST[$i]}" = --name ] && REST[$((i + 1))]="sim_${SIM_ENGINE}_$([ "$SIM_DR" != off ] && echo dr_)${REST[$((i + 1))]}"
            done
          fi
          $DC run --rm "${SIM_ENV[@]}" lerobot ./scripts/robot/record.sh "${REST[@]}" ;;
  infer) needs_docker infer;     grant_display; sim_up "$@"   # run a trained policy (sync/rtc/async)
          $DC run --rm "${SIM_ENV[@]}" lerobot ./scripts/robot/infer.sh "${REST[@]}" ;;
  policy-serve)         # THE GPU HALF of remote inference. No arm, no cameras: this is
                        # the box with the GPU, which may be anywhere. Runs natively
                        # when there is no Docker, the same as the training commands.
             #
             # The port has to be PUBLISHED, which `compose run` does not do on its
             # own, and a server that binds 127.0.0.1 INSIDE a container is
             # unreachable even when it is. So the container binds 0.0.0.0 and the
             # publish maps it to the host's loopback: the host still listens only on
             # 127.0.0.1, which is the property the SSH-tunnel story depends on.
             # --expose puts it on the LAN instead, and says so.
             rport=8080; rbind=127.0.0.1; rargs=()
             while [ $# -gt 0 ]; do
               case "$1" in
                 --port) rport="$2"; rargs+=("$1" "$2"); shift 2 ;;
                 --port=*) rport="${1#*=}"; rargs+=("$1"); shift ;;
                 --expose) rbind=0.0.0.0; shift ;;
                 *) rargs+=("$1"); shift ;;
               esac
             done
             if [ "$MODE" = native ]; then
               python scripts/remote/serve.py "${rargs[@]}"
             else
               [ "$rbind" = 0.0.0.0 ] && echo "publishing ${rport} on ALL interfaces"
               $DC -f docker-compose.train.yml run --rm \
                 -p "${rbind}:${rport}:${rport}" train \
                 python scripts/remote/serve.py --host 0.0.0.0 "${rargs[@]}"
             fi ;;
  infer-remote)         # THE ROBOT HALF. Owns the bus and the cameras and executes the
                        # chunks a remote policy-serve returns.
             needs_docker infer-remote; sim_up "$@"
             $DC run --rm "${SIM_ENV[@]}" lerobot python scripts/remote/client.py "${REST[@]}" ;;
  home) needs_docker home;      $RUN python webui/home.py "$@" ;;               # move follower to calibrated-zero
  eval) needs_docker eval;      $RUN python -m evals.run "$@" ;;               # Inspect Robots benchmark: LLM agent or VLA
  eval-preflight) needs_docker eval-preflight; $RUN inspect-robots-so101-preflight "$@" ;;  # prove compat, no motion
  eval-amend)           # correct a mis-recorded operator verdict into a NEW log.
             # Never edits the original: the amended copy carries provenance in the
             # trial's metadata (source log, verdict before/after, reason).
             needs_docker eval-amend
             $RUN python -m evals.amend "$@" ;;
  eval-cost)            # LLM tokens and dollars per trial, read from an eval log.
             # Only the agent policy has a token bill; openpi/lerobot run locally.
             needs_docker eval-cost
             $RUN python -m evals.cost "$@" ;;
  eval-video)           # encode per-trial, per-camera MP4s from a run's stored frames.
             # Separate from eval-view: `view` renders the report (which reads frames
             # via the policy transcript), `video` reads the frames directory directly.
             needs_docker eval-video
             log="${1:-}"; shift || true
             if [ -z "$log" ]; then
               log=$(ls -1t outputs/evals/*.json 2>/dev/null | head -1)
               [ -n "$log" ] || { echo "no eval logs in outputs/evals" >&2; exit 1; }
               echo "newest log: $log"
             fi
             $RUN inspect-robots video "$log" "$@" ;;
  dagger)               # DAgger on the openpi checkpoint: the policy drives, you take
                        # over with the leader, and your corrections are recorded as a
                        # LeRobotDataset with an `intervention` column.
             # le101 ships `lerobot-rollout --strategy.type=dagger`, which is the same
             # idea — but it loads the policy through lerobot's factory and this
             # checkpoint is an openpi orbax directory. Same strategy, openpi's policy.
             #
             # Its own compose service: this one needs the LEADER arm as well.
             needs_docker dagger
             # --stages: the placement page (http://localhost:PORT/place) shows where to
             # put the cap and mug for every episode, drawn by a MuJoCo stage renderer
             place=()
             case " $* " in
               *" --stages "*)
                 stage_up
                 port="${OPENPI_WEBUI_PORT:-8001}"; echo "placement page -> http://localhost:${port}/place"
                 place=(-e "STAGE_SOCK=/workspace/$STAGE_SOCK" -e PYTHONPATH=/workspace/sim -p "${port}:8000") ;;
             esac
             $DC -f docker-compose.openpi.yml run --rm "${place[@]}" openpi-dagger \
               python scripts/openpi/dagger.py "$@" ;;
  dagger-save-test)     # prove a recorded session survives being written: create,
                        # record, discard one episode, finalize, reopen, read it back.
                        # No arm, no policy, no GPU -- it is the dataset plumbing only,
                        # and it is what caught dagger.py writing an unreadable dataset.
             needs_docker dagger-save-test
             $DC -f docker-compose.openpi.yml run --rm openpi \
               python scripts/openpi/dagger_save_test.py "$@" ;;
  dagger-video)         # render a DAgger episode to MP4 with the handovers drawn on it:
                        # green while the policy drove, amber while you did, and a
                        # timeline of every intervention. The `intervention` column is
                        # the one thing the raw video cannot show -- a correction looks
                        # exactly like autonomous execution.
             needs_docker dagger-video
             $DC -f docker-compose.openpi.yml run --rm openpi \
               python scripts/openpi/dagger_video.py "$@" ;;
  eval-shrink)          # decimate a run's stored frames to the size the report renders.
             # 640x480 costs 55 MB/s of arm time and the report shows it at 320x240
             # (inspect_robots/_html.py::_FRAME_MAX_SIDE = 448, decimated by striding),
             # so this stores what would be displayed: 4x smaller, byte-identical
             # output, flipbook and transcript frames both intact. MP4s are encoded
             # first by default, since the encoder reads the frames this shrinks.
             #
             # IN A CONTAINER because the frames are root-owned: the eval writes them
             # as root, so a host-side sweep gets EACCES on every file.
             needs_docker eval-shrink
             $RUN python -m evals.shrink "$@" ;;
  eval-view)            # browse the eval logs: scores, policy transcript, and one
             # composite MP4 per trial (needs the run to have stored frames, which
             # evals/run.py does by default). --host 0.0.0.0 because it is serving
             # from inside the container.
             needs_docker eval-view
             port="${EVAL_VIEW_PORT:-8300}"; echo "eval reports -> http://localhost:${port}"
             # RENDER FIRST, THEN SERVE A STATIC DIRECTORY -- do not use `view --serve`.
             # The renderer sets video_eligible = ... and not serve_pass, so a served
             # pass NEVER encodes the per-trial composite MP4; it always falls back to
             # the lightweight flipbook. A plain pass does encode it, and the result is
             # ordinary static HTML that any server can hand out.
             #
             # --frames-budget 0 for the same reason from the other direction: the
             # default is 50 MB per page and video is skipped whenever that budget
             # truncates, silently, leaving only an "embedded media truncated" line in
             # the header. Pass --frames-budget N to cap it again if a page gets
             # unwieldy -- with video embedded these pages run to ~40 MB per trial.
             $DC run --rm -p "${port}:8300" lerobot sh -c \
               "inspect-robots view outputs/evals --frames-budget 0 $* \
                && python -m http.server 8300 --bind 0.0.0.0 --directory outputs/evals/html" ;;
  eval-openpi)          # the openpi (JAX) pi0.5 checkpoint on the same benchmark, with
                        # inference overlapped and the chunk seam pinned (--mode rtc).
             # Its own image because openpi pins jax and its own lerobot; the task,
             # the rig config and evals/run.py are shared with ./robot eval.
             needs_docker eval-openpi
             $DC -f docker-compose.openpi.yml run --rm openpi \
               python -m evals.run --policy openpi "$@" ;;
  webui) needs_docker webui;     sim_up "$@"; port="${WEBUI_PORT:-8000}"; echo "web UI -> http://localhost:${port}"
             $DC run --rm "${SIM_ENV[@]}" -p "${port}:8000" lerobot python webui/app.py ;;
  data) needs_docker data;      grant_display; $RUN ./scripts/robot/data.sh "$@" ;;   # dataset tools: viz / upload / delete / list
  joint-check)          # read both arms and say where they disagree. MOVES NOTHING.
                        # After a collision, use this to measure the offset BEFORE
                        # touching calibration -- a crash moves metal, not encoders.
             needs_docker joint-check
             $RUN python scripts/robot/joint_check.py "$@" ;;
  joint-hold)           # hold ONE joint at a known reading while you bolt its link back
                        # on. Torque stays ON when it exits, on purpose: mid-assembly an
                        # arm that goes limp is how the next thing breaks.
             needs_docker joint-hold
             $RUN python scripts/robot/joint_hold.py "$@" ;;
  joint-offset)         # re-align ONE joint's zero after its horn slipped, by shifting
                        # its homing_offset. NOT a recalibration: the frame every
                        # checkpoint was trained in is preserved. Dry run unless --apply.
             needs_docker joint-offset
             $RUN python scripts/robot/joint_offset.py "$@" ;;
  sysid-record)         # play the identification motions on the arm and record it, for
                        # `real2sim mujoco sysid-fit`. Every motion is played in the twin
                        # first. --payload G: a second run holding an object of G grams.
             needs_docker sysid-record; sim_up "$@"
             payload=0; yes=()
             while [ ${#REST[@]} -gt 0 ]; do
               case "${REST[0]}" in
                 --payload) payload="${REST[1]:?--payload needs grams}"; REST=("${REST[@]:2}") ;;
                 --yes) yes=(--yes); REST=("${REST[@]:1}") ;;
                 *) echo "sysid-record: unknown option ${REST[0]}" >&2; exit 2 ;;
               esac
             done
             bash sim/real2sim/mujoco/run.sh sysid-plan --payload "$payload"
             plan=plan.npz; [ "$payload" != 0 ] && plan=plan_payload.npz
             $DC run --rm "${SIM_ENV[@]}" lerobot python scripts/robot/sysid_record.py "${yes[@]}" \
               --plan "sim/outputs/real2sim/${R2S_DATASET:-testingt_real2sim_20260927_152936}/sysid/$plan" ;;
  calibrate) needs_docker calibrate; $RUN ./scripts/robot/calibrate.sh "$@" ;;
  login)     bash ./scripts/setup/login.sh "$@" ;;  # HF + wandb tokens -> .env.local (host-side)
  train)     native_or train_run bash scripts/robot/train.sh "$@" ;;    # LoRA fine-tune on the GPU
  preflight) native_or train_run bash scripts/setup/preflight.sh "$@" ;; # check GPU/VRAM/RAM/disk first
  openpi-eval|openpi)   # reference stack: openpi (JAX) policy on the real arm
             needs_docker openpi-eval; sim_up "$@"
             $DC -f docker-compose.openpi.yml run --rm "${SIM_ENV[@]}" openpi \
               python scripts/openpi/evaluate.py "${REST[@]}" ;;
  openpi-webui)         # same browser panel, openpi backend (separate port)
             needs_docker openpi-webui; sim_up "$@"
             port="${OPENPI_WEBUI_PORT:-8001}"; echo "openpi web UI -> http://localhost:${port}"
             $DC -f docker-compose.openpi.yml run --rm "${SIM_ENV[@]}" -p "${port}:8000" openpi \
               python webui/app.py ;;
  sim-eval)             # score a checkpoint on the live sim: N trials graded by the sim
                        # (openpi /checkpoints/<run>, or a lerobot repo id / dir -> the lerobot image)
             needs_docker sim-eval
             case " $* " in
               *" --report "*|*" --compare "*)   # rebuild a report / compare runs: no sim needed
                 $DC -f docker-compose.openpi.yml run --rm -e PYTHONPATH=/workspace/sim openpi \
                   python scripts/openpi/sim_eval.py "$@" ;;
               *)
                 case " $* " in *" --sim "*|*" --sim="*) ;; *) set -- --sim mujoco "$@" ;; esac  # not --sim-layout etc.
                 sim_up "$@"
                 # openpi checkpoints are /checkpoints/<run> dirs with params/; anything else is
                 # a lerobot policy, which needs CUDA torch: the lerobot image (lerobot_chunker.py)
                 pol=""; for ((i = 0; i < ${#REST[@]}; i++)); do
                   [ "${REST[$i]}" = --policy ] && pol="${REST[$((i + 1))]}"
                   case "${REST[$i]}" in --policy=*) pol="${REST[$i]#--policy=}" ;; esac
                 done
                 if [ -n "$pol" ] && [ "${pol#/}" = "$pol" ]; then
                   echo "lerobot policy: $pol (lerobot image)"
                   $DC run --rm "${SIM_ENV[@]}" lerobot python scripts/openpi/sim_eval.py "${REST[@]}"
                 else
                   $DC -f docker-compose.openpi.yml run --rm "${SIM_ENV[@]}" openpi \
                     python scripts/openpi/sim_eval.py "${REST[@]}"
                 fi ;;
             esac ;;
  real-eval)            # the Eval page on the REAL arm: seeded stages drawn by MuJoCo, operator grades
                        # --lerobot: lerobot models (a Hub id), in the lerobot image, instead of openpi's
                        # --stage-layout organizer: the organizer task's stages
                        # --sim mujoco: the same page on the live twin, no arm (stages reset the sim)
             needs_docker real-eval; sim_up "$@"
             lr=""; layout=random:1; set -- "${REST[@]}"
             while [ $# -gt 0 ]; do
               case "$1" in
                 --lerobot) lr=1; shift ;;
                 --stage-layout) layout="$2"; shift 2 ;;
                 *) echo "real-eval: unknown option $1" >&2; exit 2 ;;
               esac
             done
             ev=(-e "STAGE_LAYOUT=$layout" -e PYTHONPATH=/workspace/sim)
             if [ -n "$SIM_ENGINE" ]; then ev=("${SIM_ENV[@]}" -e "STAGE_LAYOUT=$layout")
             else stage_up; ev+=(-e "STAGE_SOCK=/workspace/$STAGE_SOCK"); fi
             port="${OPENPI_WEBUI_PORT:-8001}"; echo "eval page -> http://localhost:${port}/eval"
             if [ -n "$lr" ]; then
               $DC run --rm "${ev[@]}" -e LEROBOT_CHUNK_LOOP=1 -p "${port}:8000" lerobot python webui/app.py
             else
               $DC -f docker-compose.openpi.yml run --rm "${ev[@]}" -p "${port}:8000" openpi python webui/app.py
             fi ;;
  openpi-build) if [ "$MODE" = native ]; then bash ./scripts/openpi/setup_cloud.sh
                else $DC -f docker-compose.openpi.yml build "$@"; fi ;;
  rtc-parity)           # check openpi's RTC port against lerobot's, in both images
             needs_docker rtc-parity
             ref="${1:-/workspace/outputs/rtc_ref.json}"
             $DC run --rm --entrypoint python lerobot scripts/openpi/rtc_parity.py --dump "$ref" \
               && $DC -f docker-compose.openpi.yml run --rm openpi-train \
                    python scripts/openpi/rtc_parity.py --check "$ref" ;;
  # --- sim2real (Isaac Sim) -------------------------------------------------
  # These do NOT go through Docker: Isaac Sim is a native conda install that needs
  # the GPU plus a large shader/asset cache in $HOME. scripts/sim/sim.sh picks the env.
  sim-assets)           # convert the printed CAD (STL) into simulatable USD
             bash ./scripts/sim/sim.sh scripts/sim/convert_assets.py "$@" ;;
  sim-play)             # build the push-T scene, step it, render both cameras
             bash ./scripts/sim/sim.sh scripts/sim/play.py "$@" ;;
  sim-train)            # train a policy with rsl_rl PPO (reach, by default)
             # HEADLESS unless you ask for --gui: rendering 4096 arms is most of
             # the cost of training them. Checkpoints and tensorboard logs land in
             # sim/outputs/rsl_rl/<experiment>/<timestamp>/, and wandb is on when
             # there are credentials for it -- the same rule ./robot train follows.
             bash ./scripts/sim/sim.sh scripts/sim/train.py "$@" ;;
  sim-policy)           # run a trained checkpoint and report its tracking error
             # Windowed by default, the opposite of sim-train: this one is for
             # watching. Defaults to the newest so101_reach checkpoint.
             #   --goal task    (default) the env samples a new target every 4 s
             #   --goal manual  one arm, and you drag /World/GoalHandle or use
             #                  W/S A/D Q/E to move the target yourself
             #   --goal auto    one arm, target walking a circle; works headless
             #   --real         put the REAL arm in the loop: a ghost arm in the
             #                  viewport shows where it actually is. Starts the
             #                  bus-side bridge in the container and stops it after.
             #   --engage       with --real, actually command the arm. Without it
             #                  the bridge is read-only and NOTHING MOVES.
             _real=0; _engage=0
             for _a in "$@"; do
               [ "$_a" = "--real" ] && _real=1
               [ "$_a" = "--engage" ] && _engage=1
             done
             if [ "$_real" = 1 ]; then
               # Same shape as sim-teleop: Isaac must run natively for the GPU, the
               # serial bus must run in Docker, so start the bridge here and clean it
               # up on the way out however this exits.
               needs_docker "sim-policy --real"
               _fresh() { python3 -c "
import json,pathlib,sys,time
f=pathlib.Path('sim/outputs/policy/state.json')
sys.exit(0 if f.exists() and time.time()-json.loads(f.read_text())['t'] < 3 else 1)
" 2>/dev/null; }
               echo "starting the policy bridge in the background ..."
               [ "$_engage" = 1 ] \
                 && echo "  --engage: THE ARM WILL MOVE. Keep a hand near the power." \
                 || echo "  read-only: the bridge will not command anything."
               _bridge=$($DC run -d lerobot python scripts/robot/policy_bridge.py \
                          $([ "$_engage" = 1 ] && echo --engage)) || exit 1
               trap '[ -n "$_bridge" ] && { docker stop -t 2 "$_bridge" >/dev/null 2>&1; docker rm -f "$_bridge" >/dev/null 2>&1; }' EXIT INT TERM
               for _ in $(seq 1 60); do _fresh && break; sleep 1; done
               if ! _fresh; then
                 echo "the bridge never published arm state. Its output:" >&2
                 docker logs "$_bridge" 2>&1 | tail -20 >&2
                 exit 1
               fi
             fi
             bash ./scripts/sim/sim.sh scripts/sim/policy.py "$@" ;;
  policy-bridge)        # the bus side of sim-policy --real, on its own
             # sim-policy --real starts this for you. Run it yourself when you want
             # it in its own terminal, or to watch the arm's state without Isaac.
             needs_docker policy-bridge
             $RUN python scripts/robot/policy_bridge.py "$@" ;;
  leader-publish)       # stream the leader's joint angles to sim/outputs/calib/joints.json
             # The serial buses live in Docker, so anything reading an arm runs here.
             # Two consumers: calib-capture (which cannot open the follower bus
             # itself while this holds it) and sim-teleop.
             #   --no-follower  publish the LEADER only, driving nothing. Use this
             #                  for sim-teleop, where the simulator IS the follower
             #                  and a real arm lurching to meet the leader is just
             #                  a hazard.
             needs_docker leader-publish
             $RUN python scripts/sim/calibrate_extrinsics.py teleop "$@" ;;
  sim-record)           # teleoperate the sim and record a LeRobot dataset
             # Same one-command shape as sim-teleop: the joint publisher is started
             # in the container, the sim runs natively, and both are cleaned up.
             # Randomizes the T, the goal and the whole scene between episodes.
             _fresh() { python3 -c "
import json,pathlib,sys,time
f=pathlib.Path('sim/outputs/calib/joints.json')
sys.exit(0 if f.exists() and time.time()-json.loads(f.read_text())['t'] < 3 else 1)
" 2>/dev/null; }
             _pub=""
             if _fresh; then
               echo "using the joint stream that is already running"
             else
               needs_docker sim-record
               echo "starting the leader publisher in the background ..."
               _pub=$($DC run -d lerobot \
                        python scripts/sim/calibrate_extrinsics.py teleop --no-follower) || exit 1
               trap '[ -n "$_pub" ] && { docker stop -t 2 "$_pub" >/dev/null 2>&1; docker rm -f "$_pub" >/dev/null 2>&1; }' EXIT INT TERM
               for _ in $(seq 1 60); do _fresh && break; sleep 1; done
               if ! _fresh; then
                 echo "the publisher never produced fresh angles. Its output:" >&2
                 docker logs "$_pub" 2>&1 | tail -20 >&2
                 exit 1
               fi
             fi
             bash ./scripts/sim/sim.sh scripts/sim/record.py "$@" ;;
  sim-teleop)           # drive the Isaac scene from the real leader arm
             # ONE command. Isaac must run natively (GPU, shader cache) and the
             # serial bus must run in Docker, so this starts the publisher in the
             # background, runs the sim against it, and stops it again. Nothing to
             # coordinate across two terminals.
             #
             # If something is already publishing fresh angles -- you started
             # leader-publish yourself, or calib-teleop is up for a calibration --
             # that is left alone and simply consumed.
             _fresh() { python3 -c "
import json,pathlib,sys,time
f=pathlib.Path('sim/outputs/calib/joints.json')
sys.exit(0 if f.exists() and time.time()-json.loads(f.read_text())['t'] < 3 else 1)
" 2>/dev/null; }
             _pub=""
             if _fresh; then
               echo "using the joint stream that is already running"
             else
               needs_docker sim-teleop
               echo "starting the leader publisher in the background ..."
               # -d without --rm on purpose: --rm deletes the container the moment
               # it exits, so when the publisher dies at startup `docker logs` finds
               # nothing and the failure is unreportable. Remove it in the trap.
               _pub=$($DC run -d lerobot \
                        python scripts/sim/calibrate_extrinsics.py teleop --no-follower) || exit 1
               trap '[ -n "$_pub" ] && { docker stop -t 2 "$_pub" >/dev/null 2>&1; docker rm -f "$_pub" >/dev/null 2>&1; }' EXIT INT TERM
               for _ in $(seq 1 60); do _fresh && break; sleep 1; done
               if ! _fresh; then
                 echo "the publisher never produced fresh angles. Its output:" >&2
                 docker logs "$_pub" 2>&1 | tail -20 >&2
                 exit 1
               fi
             fi
             bash ./scripts/sim/sim.sh scripts/sim/teleop.py "$@" ;;
  sim-shell)            # a python REPL inside the Isaac Sim environment
             bash ./scripts/sim/sim.sh "$@" ;;
  real2sim)             # replay the real episodes physically in MuJoCo and Isaac (sim/real2sim)
             bash ./scripts/sim/real2sim.sh "$@" ;;
  sim-camera-check)     # check the sim's camera assumptions against the real ones
             python3 ./scripts/sim/camera_check.py "$@" ;;
  sim-calibrate)        # measure real intrinsics from a checkerboard
             python3 ./scripts/sim/calibrate_cameras.py "$@" ;;
  sim-compare-cameras)  # sim render next to a live capture, for tuning extrinsics
             python3 ./scripts/sim/compare_cameras.py "$@" ;;
  print-targets)        # every printable: checkerboard, charuco, push-T goal
             python3 ./scripts/sim/print_targets.py "$@" ;;
  calib-board)          # just the ChArUco board (print-targets makes all three)
             python3 ./scripts/sim/calibrate_extrinsics.py board "$@" ;;
  calib-capture)        # record arm poses looking at the board
             # On the HOST: the live preview needs a GUI OpenCV and the container
             # ships the headless build. It shells into the container for each joint
             # read, which is the only part that needs lerobot and the serial bus.
             needs_docker calib-capture
             python3 ./scripts/sim/calibrate_extrinsics.py capture "$@" ;;
  calib-teleop)         # drive the follower from the leader, publishing its joints
             # The calibration flow's name for leader-publish: same publisher, but
             # this one DOES drive the follower, because calibration needs the real
             # arm to move to each pose. Leave it running in one terminal while
             # calib-capture runs in another -- the follower bus can only be opened
             # once, so capture reads the joints this publishes rather than the arm.
             needs_docker calib-teleop
             $RUN python scripts/sim/calibrate_extrinsics.py teleop "$@" ;;
  calib-solve)          # solve both cameras' pose in the robot base frame
             python3 ./scripts/sim/calibrate_extrinsics.py solve "$@" ;;
  # openpi training (GPU only, no arm). Norm stats MUST run first: openpi does not
  # compute them during training, and without them the run trains on wrong statistics.
  # openpi's scripts live in the submodule (/opt/openpi), but we stay in /workspace so
  # its ./checkpoints and ./assets land in this repo (gitignored) instead of inside the
  # submodule checkout.
  openpi-norm-stats)
             native_or openpi_run bash scripts/openpi/train.sh --norm-stats-only "$@" ;;
  openpi-train)
             native_or openpi_run bash scripts/openpi/train.sh "$@" ;;   # computes norm stats if absent
  openpi-dagger-train)  # a DAgger ROUND: continue an existing checkpoint on corrective
                        # data, sampling the operator's frames harder than the policy's
                        # own. --init-from is what makes it a round -- it warm-starts,
                        # inherits the parent's norm stats rather than recomputing them,
                        # and fits the LR schedule to the round's length.
             native_or openpi_run bash scripts/openpi/train.sh --dagger "$@" ;;
  openpi-sirius-train)  # a SIRIUS round (Liu et al. RSS 2023): retrain on demos + every rollout so far,
                        # class-weighted (demo / robot / intervention / pre-intervention). The
                        # dataset comes from `./robot sirius-build`; pass --init-from to warm-start
             native_or openpi_run bash scripts/openpi/train.sh --sirius "$@" ;;
  sirius-build)         # demos + `./robot dagger` rollouts -> one Sirius training set
             needs_docker sirius-build
             $RUN python scripts/robot/sirius_build.py "$@" ;;
  openpi-dagger-stats)  # what a round WOULD sample, before spending a GPU on it.
                        # Reads three scalar columns; opens no video.
             native_or openpi_run python scripts/openpi/dagger_weights.py "$@" ;;
  run)       grant_display; $RUN "$@" ;;      # raw: ./robot run lerobot-train ...
  help|-h|--help|"")
    cat <<'EOF'
robot — one entrypoint for the SO-ARM101, on any box

Docker is detected, not assumed. With Docker (this workstation, an SSH machine that
has it) everything runs in the images; without it (a Vast.ai container, which cannot
nest Docker) the training commands run natively instead — same commands either way.
Force with ROBOT_MODE=native|docker. Commands that drive the arm need Docker and say
so rather than failing with "docker: command not found".

  ./robot setup                 prepare this box: build the image, or install
                                natively when there is no Docker (add --openpi)
  ./robot build                 same thing (alias)
  ./robot joint-check [--watch] read both arms and show where they disagree (no motion)
  ./robot joint-hold --joint J --degrees 0      hold one joint at a known angle while you
                                bolt its link back on (--free to release it instead)
  ./robot joint-offset --joint J --degrees D [--apply]
                                re-align one joint after a slipped horn, keeping the
                                frame your trained models depend on
  ./robot calibrate follower    calibrate an arm (follower|leader)
                                WARNING: redefines the joint frame -> every checkpoint
                                trained on absolute targets is then in a different one
  ./robot teleop [--cams 3]     teleoperate (2 cams default)
  ./robot record --name N --task "..." [--episodes 50] [--cams 3] [--push]
  ./robot preflight [--smoke]   check GPU/VRAM/RAM/disk before a long run
  ./robot train --dataset U/D --name RUN [--steps 20000] [--batch 16] [--push]
                                LoRA fine-tune, LEROBOT stack (pytorch)
  ./robot infer --policy R --task "..." [--rtc|--async] [--duration 60]   run a trained policy
  ./robot teleop|record|infer|infer-remote|openpi-eval|webui|openpi-webui ... --sim mujoco|isaac
                                the same command against the live sim instead of the arm
                                (real leader; [--sim-layout real:N|random[:K]|organizer|screw_jar] [--sim-viewer];
                                l = new object layout; see sim/real2sim/live/README.md)
  ./robot sim-eval --policy /checkpoints/X [--episodes 100] [--timeout 45]
  ./robot sim-eval --policy U/lerobot_model ...   a lerobot policy (Hub id or dir): same stages and loop, lerobot image
                                score an openpi checkpoint on the MuJoCo sim: seeded trials
                                graded by the sim, report + failure map + videos in
                                outputs/sim_eval/ (--report DIR, --compare DIR_A DIR_B)
  ./robot real-eval             the web UI's Eval page on the real arm (http://localhost:PORT/eval):
                                MuJoCo draws each seeded stage, outlines on the live camera
                                show where the cap and mug go, you grade each trial; the
                                same stages and report as sim-eval (--sim mujoco on
                                openpi-webui runs the page against the sim instead)
  ./robot openpi-train --exp-name=RUN [--overwrite|--resume]
                                LoRA fine-tune, OPENPI stack (jax). An ALTERNATIVE to
                                `train`, not a follow-up: pick one. Dataset comes from
                                the config, and norm stats are computed automatically.
  ./robot openpi-dagger-stats --dataset U/D
                                what a DAgger round would sample: operator share of the
                                frames, and of the DRAWS after weighting. Costs no GPU.
  ./robot openpi-dagger-train --init-from CKPT --data.repo-id U/D --exp-name=RUN --steps 3000
  ./robot sirius-build --name SET --demos U/DEMOS --rollouts U/R1[,U/R2...]
                                Sirius: demos + DAgger rollouts in one set, frames flagged
  ./robot openpi-dagger-stats --dataset U/SET --scheme sirius   what a Sirius round would draw
  ./robot openpi-sirius-train --data.repo-id=U/SET --exp-name=RUN [--memory N --memory-strategy lfi]
                                a DAgger ROUND: continue CKPT on corrective data, with
                                the operator's frames sampled harder than the policy's.
                                --human-weight/--auto-weight to retune (1.0/0.5), and
                                --pre-window-s for how much of the failure run-up to
                                fade out (5 s). Norm stats are INHERITED from CKPT.
  ./robot policy-serve --port 8080     serve a policy from THIS box's GPU over gRPC
                                (the GPU half; no arm needed). --list shows what it
                                can serve. Binds 127.0.0.1 by default — the link is
                                unauthenticated, so cross machines with an SSH tunnel
  ./robot infer-remote --server HOST:PORT --policy molmoact2 --task "..."
                                drive THIS arm from a policy on another machine.
                                --chunk-threshold is the latency budget: re-query
                                when that fraction of the action queue remains
  ./robot openpi-build                 build the openpi (JAX) reference image
  ./robot openpi-eval --policy P --task "..." [--actions 15] [--dry-run] [--rtc]
                                openpi checkpoint on the arm + latency report
  ./robot rtc-parity            check openpi's real-time-chunking port against
                                lerobot's reference implementation (no arm needed)
  ./robot sim-assets            convert the printed T + camera mount CAD to USD
  ./robot sim-play [--gui]      build the push-T scene in Isaac Sim and check it
  ./robot sim-train             train reach with rsl_rl PPO (headless, 4096 envs)
                                --task Agent101-So101-Reach-DR for randomized gains
                                wandb on when credentials exist, as ./robot train;
                                --no-wandb / --wandb-offline / --name to override
                                tensorboard --logdir sim/outputs/rsl_rl
  ./robot sim-policy            watch the newest checkpoint and score its tracking
  ./robot sim-policy --goal manual
                                one arm, and you drag the goal around while the
                                policy chases it (--goal auto to run it hands-free)
  ./robot sim-policy --real --goal manual
                                the same, with the REAL arm in the loop: a ghost arm
                                shows where it is. Read-only until you add --engage
  ./robot policy-bridge         just the bus side, if you want it in its own terminal
  ./robot sim-teleop            drive the Isaac scene from the real leader arm
                                (starts and stops the joint publisher for you)
  ./robot leader-publish --no-follower
                                just the publisher, if you want it in its own
                                terminal
  ./robot sim-play --gui --pose physics off, so prims can be dragged; prints the
                                camera-mount transform on exit
  ./robot sim-camera-check      verify the sim camera model against the real cameras
  ./robot real2sim <track> ...  real2sim replay harness; core: extract | info | meshes | test
  ./robot sim-calibrate --camera front|grip   measure real intrinsics (checkerboard)
  ./robot sim-compare-cameras   sim render vs live capture, to tune camera placement
  ./robot print-targets         PDFs to print: checkerboard, charuco, push-T goal
  ./robot calib-board           just the charuco
  ./robot calib-teleop          drive the arm from the leader while calibrating
  ./robot calib-capture         record poses (run calib-teleop in another terminal)
  ./robot calib-solve           solve where both cameras are, in the base frame
                                to measure where both cameras really are (extrinsics)
  ./robot webui                        browser control panel: home/infer/record/params
                                       loads lerobot, openpi and mjlab RL (.onnx) policies
  ./robot eval --policy agent --dry-run          Inspect Robots eval, mock world (no arm)
  ./robot eval --policy agent --model openai/gpt-6-astra    LLM agent on the real arm
  ./robot eval-openpi                           the working openpi pi0.5, same benchmark
  ./robot eval-openpi --task cap-quadrants      cap in a lower table quadrant, cup re-drawn
                                                at random each trial (2 scenes x 5 = 10)
  ./robot eval-openpi --mode sync|async|rtc     how chunks are executed: rtc (default) overlaps
                                                inference and pins the seam; sync is the old path
  ./robot eval --policy lerobot --checkpoint <hub-id>       a lerobot VLA on the same task
  ./robot eval-preflight --dry-run              prove the 6-D contract lines up, no motion
  ./robot eval-view                             browse eval logs: scores, transcript, camera frames
  ./robot eval-video [LOG]                      encode per-trial MP4s (newest log by default)
  ./robot eval-shrink [LOG] [--dry-run]         shrink stored frames to what the report renders
                                                (4x, identical output); --watch during a session
  ./robot dagger-video --dataset you/rollout_NAME   render its episodes to MP4, with the
                                                handovers burnt in (green policy / amber you)
  ./robot dagger --dataset you/rollout_NAME --stages   ... with a page showing where to place
                                the cap and mug for each episode (seeds 5000+)
  ./robot dagger --dataset you/rollout_NAME     DAgger: the policy drives, you take over with the
                                                leader; both segments recorded, yours tagged
                                                intervention=True. space=pause, tab=take over,
                                                right=save episode, left=discard a failed one,
                                                esc=quit (lerobot's own recording keys).
                                                --display_data for the live rerun view
  ./robot eval-cost [LOG]                       LLM tokens + $ per trial (newest log by default)
  ./robot eval-amend --scene S --judgement n --note "..."   correct a verdict into a new log
  ./robot home                         move follower to calibrated-zero pose
  ./robot data list                    list recorded datasets
  ./robot data viz --name N [--episode 0]      visualize an episode (scrubbable)
  ./robot data upload --name N                 push a dataset to Hugging Face
  ./robot data delete --name N --episodes 3,5  remove episodes (add --new-name to keep source)
  ./robot data repair --name N [--apply]       fix "Episode length mismatch" before delete
  ./robot data merge  --name OUT --from A,B,C  concatenate datasets into one
  ./robot doctor                pre-flight: check cameras stream + USB health
  ./robot login                 store HF + wandb tokens once (./robot login --status)
  ./robot stop                  force-stop a wedged run (if ctrl-c won't quit)
  ./robot shell                 drop into a container shell
  ./robot run <lerobot-cmd ...> run any lerobot command raw

Shared config (ports, ids, cameras) lives in .env.
EOF
    ;;
  *) echo "unknown command: $cmd (try ./robot help)" >&2; exit 1 ;;
esac
