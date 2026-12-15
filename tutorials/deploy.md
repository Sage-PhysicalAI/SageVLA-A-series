# Tutorial: Zero-Shot Deployment
Run **[`InternRobotics/SageVLA-A2-base`](https://huggingface.co/InternRobotics/SageVLA-A2-base)** zero-shot either in **simulation** on the calibrated **ARX-ACONE** digital twin (**[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)** or **[RoboDojo](https://robodojo-benchmark.com/)** — no robot hardware or simulator source edits needed) or directly on **physical ARX-ACONE / ARX-LIFT2** hardware.

<details>
<summary><b>(Optional) First-Time Conda Environment &amp; Model Setup</b></summary>

1. Prepare the `sagevla` conda environment and apply the Qwen3.5 patch ([Installation Tutorial](installation.md)).
2. *(Optional)* Pre-download `SageVLA-A2-base` locally (if skipped, all commands below automatically load `./checkpoints/SageVLA-A2-base` when present or download `InternRobotics/SageVLA-A2-base` from HuggingFace):
   ```bash
   hf download InternRobotics/SageVLA-A2-base --local-dir checkpoints/SageVLA-A2-base
   ```

</details>

---

## 1. Play in Simulation

<table>
  <tr>
    <td align="center" width="50%">
      <img src="../assets/sim_robotwin_place_empty_cup.webp" alt="RoboTwin ARX-ACONE place_empty_cup" height="165" /><br />
      <sub><b>RoboTwin 2.0 · <code>place_empty_cup</code></b><br /><i>"Use the right arm to pick up the empty cup and place it onto the coaster"</i></sub>
    </td>
    <td align="center" width="50%">
      <img src="../assets/sim_robodojo_stack_bowls.webp" alt="RoboDojo ARX-ACONE stack_bowls" height="165" /><br />
      <sub><b>RoboDojo · <code>stack_bowls</code></b><br /><i>"Use the right arm to pick up the middle white bowl and stack it into the right white bowl"</i></sub>
    </td>
  </tr>
</table>

### A. RoboTwin 2.0 (`--robot acone_sim` · 50 Tasks)

<details>
<summary><b>(Optional) First-Time RoboTwin 2.0 Setup</b></summary>

Clone [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) at `../RoboTwin`, `third_party/RoboTwin`, or `export ROBOTWIN_ROOT=/path/to/RoboTwin`, and download its object assets:

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git ../RoboTwin
cd ../RoboTwin && bash script/_download_assets.sh
```

A separate `robotwin` conda environment is auto-discovered if SAPIEN 3 is not in `sagevla` (or set `export ROBOTWIN_PYTHON=/path/to/python`). Check setup anytime via `python -m deploy.acone_sim check`.

</details>

```bash
# 1) Interactive playground: pick any of 50 tasks & test custom prompts live without reloading the model
#    After each episode: [Enter/r] replay | [n] next seed | [i] new prompt | [t] switch task | [e] exit
python deploy/infer_sagevla_a2.py --robot acone_sim

# 2) Single task + MP4 recording (reproduces the left demo video above)
python deploy/infer_sagevla_a2.py \
    --robot acone_sim \
    --sim-task place_empty_cup \
    --task "Use the right arm to pick up the empty cup and place it onto the coaster" \
    --sim-video outputs/acone_place_empty_cup.mp4
```

- Browse all 50 tasks: `python -m deploy.acone_sim list-tasks --descriptions` · Batch eval: `bash evaluation/RoboTwin/eval_acone_sagevla_a2.sh place_empty_cup`.

### B. RoboDojo (`arx_acone` · 20 Tasks)

<details>
<summary><b>(Optional) First-Time RoboDojo Setup</b></summary>

1. In `sagevla`: `pip install websockets pyyaml opencv-python`.
2. Install [RoboDojo](https://robodojo-benchmark.com/doc/) (Isaac Sim 5.1 / IsaacLab 2.3, conda env `RoboDojo`) at `../RoboDojo`, `third_party/RoboDojo`, or `export ROBODOJO_ROOT=/path/to/RoboDojo`. On first run, `acone.usd` is converted and cached automatically under `~/.cache/sagevla/robodojo_acone/`.

</details>

```bash
# 1) Play 1 episode on ARX-ACONE with a custom instruction (reproduces the right demo video above)
INSTRUCTION="Use the right arm to pick up the middle white bowl and stack it into the right white bowl" \
bash evaluation/RoboDojo/eval_sagevla_a2.sh stack_bowls

# 2) Default task instruction or multi-episode evaluation
bash evaluation/RoboDojo/eval_sagevla_a2.sh stack_bowls
EVAL_NUM=10 bash evaluation/RoboDojo/eval_sagevla_a2.sh "stack_bowls push_T"
```

- 3-camera rollout videos (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) are saved under `$ROBODOJO_ROOT/eval_result/RoboDojo/<task>/SageVLA_A2/arx_acone/` (see [`evaluation/RoboDojo/README.md`](../evaluation/RoboDojo/README.md) for conda env overrides and full benchmark sweeps).

---

## 2. Deploy on Physical Robot (`--robot {acone,lift2}`)

Start your ARX arm driver and 3 RGB cameras (`head`, `left_wrist`, `right_wrist`) and source your ROS workspace (custom ROS topics can be edited in [`acone_ros2_config.yaml`](../deploy/src/config/acone_ros2_config.yaml) or [`lift2_ros_config.yaml`](../deploy/src/config/lift2_ros_config.yaml)):

```bash
# ARX-ACONE (ROS2)
python deploy/infer_sagevla_a2.py \
    --robot acone \
    --task "Use the right arm to pick up the red cup and stack it into the blue cup, then use the left arm to stack the blue cup into the yellow cup" \
    --track-memory

# ARX-LIFT2 (ROS1)
python deploy/infer_sagevla_a2.py \
    --robot lift2 \
    --task "Use the left arm to place the bread slice onto the plate, then use the right arm to add the lettuce on top" \
    --track-memory
```

On startup, both arms move to home and wait for **Enter**; during execution, **`r` + Enter** resets for a new trial and **`e` + Enter** stops immediately.

---

## 3. Reasoning Modes & Prompting Tips

- **`text` *(default)*:** Generates `Memory / Scene / Subtask` before each 50-step action chunk (`--reasoning-mode text` / `REASONING_MODE=text`). Add `--track-memory` / `TRACK_MEMORY=true` on multi-step tasks.
- **`text_image`:** Also imagines future camera view(s) via IBQ before acting (`--reasoning-mode text_image --save-future-dir outputs/future_views` or `REASONING_MODE=text_image SAVE_FUTURE_DIR=outputs/future_views`).
- **`none`:** Fast action-only decoding (~130 ms/chunk with CUDA graphs); on real robots, pair `--reasoning-mode none --pipelined` for reactive continuous tasks like pouring.

> [!TIP]
> **Specify `left arm` / `right arm` and concrete sub-steps** (e.g., `"Use the right arm to pick up the middle white bowl and stack it into the right white bowl"` rather than `"Stack the bowls"`).
