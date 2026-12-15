# RoboDojo Evaluation (`SageVLA-A2` on ARX-ACONE)

Play with or evaluate **[`InternRobotics/SageVLA-A2-base`](https://huggingface.co/InternRobotics/SageVLA-A2-base)** zero-shot on the calibrated **ARX-ACONE** digital twin (`arx_acone`) inside your local **[RoboDojo](https://robodojo-benchmark.com/)** simulator — no physical robot or manual RoboDojo code edits required. On first launch, `acone.usd` is automatically converted and cached under `~/.cache/sagevla/robodojo_acone/`, with 3 calibrated D405 cameras and physical gripper state feedback + `-1.8` binary gripper control.

See also **[Zero-Shot Deployment Tutorial](../../tutorials/deploy.md)** for side-by-side RoboTwin, RoboDojo, and real-robot quickstart instructions.

---

## 1. Setup

1. **Policy environment (`sagevla`):** Follow [`tutorials/installation.md`](../../tutorials/installation.md) and install WebSocket dependencies:
   ```bash
   conda activate sagevla
   pip install websockets pyyaml opencv-python
   ```
2. **Local RoboDojo installation (`RoboDojo`):** Install [RoboDojo](https://robodojo-benchmark.com/doc/) (Isaac Sim 5.1 / IsaacLab 2.3) at `../RoboDojo`, `third_party/RoboDojo`, or `export ROBODOJO_ROOT=/path/to/RoboDojo`.
3. *(Optional)* Pre-download the checkpoint locally (if omitted, `InternRobotics/SageVLA-A2-base` or `./checkpoints/SageVLA-A2-base` is used automatically):
   ```bash
   hf download InternRobotics/SageVLA-A2-base --local-dir checkpoints/SageVLA-A2-base
   ```

---

## 2. Quick Play & Evaluation (`eval_sagevla_a2.sh`)

### A. Play / Evaluate `SageVLA-A2-base` on ARX-ACONE (`arx_acone`, Default)

```bash
# Play 1 episode on stack_bowls (saves 3-camera MP4 videos under $ROBODOJO_ROOT/eval_result/)
bash evaluation/RoboDojo/eval_sagevla_a2.sh stack_bowls

# Play with a custom natural-language instruction
INSTRUCTION="Use the right arm to pick up the middle white bowl and stack it into the right white bowl" \
bash evaluation/RoboDojo/eval_sagevla_a2.sh stack_bowls

# Multi-episode evaluation across tasks
EVAL_NUM=10 bash evaluation/RoboDojo/eval_sagevla_a2.sh "stack_bowls push_T"
```

- Override conda environments if needed: `POLICY_CONDA_ENV=sagevla EVAL_CONDA_ENV=RoboDojo`.
- Pass an explicit local path or repo ID as the first argument when needed: `EVAL_NUM=10 bash evaluation/RoboDojo/eval_sagevla_a2.sh checkpoints/SageVLA-A2-base stack_bowls`.

### B. Fine-Tuned `SageVLA-A2-RoboDojo` on Native `arx_x5`

```bash
ENV_CFG=arx_x5 EVAL_NUM=10 \
bash evaluation/RoboDojo/eval_sagevla_a2.sh InternRobotics/SageVLA-A2-RoboDojo "stack_bowls push_T"
```

---

## 3. Full Benchmark Sweep via `robodojo.sh`

Running `eval_sagevla_a2.sh` once links `SageVLA_A2` and `arx_acone` into `$ROBODOJO_ROOT`. To run RoboDojo's full benchmark sweep directly:

```bash
cd "$ROBODOJO_ROOT"

SAGEVLA_CKPT_PATH=InternRobotics/SageVLA-A2-base \
bash scripts/robodojo.sh benchmark \
    --policy-dir XPolicyLab/policy/SageVLA_A2 \
    --env-cfg arx_acone \
    --ckpt SageVLA-A2-base \
    --action-type joint \
    --policy-env sagevla \
    --eval-env RoboDojo \
    --eval-num native

bash scripts/robodojo.sh summarize
```
