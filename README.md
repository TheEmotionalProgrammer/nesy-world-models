# Towards Zero-Shot Task Transfer with Neurosymbolic World Models 🌍

Welcome to the official repository of the paper *Towards Zero-Shot Task Transfer with Neurosymbolic World
Models* (AAMAS 2027), by Isidoro Tamassia, Lennert De Smet, and Giuseppe Marra (KU Leuven).

The code covers:

- [**Training**](#training-and-imagination-finetuning) of NeSy-WMs with full,
  partial, or no symbolic supervision, and of the Dreamer baselines (Figure 4).
- [**Zero-shot adaptation by imagination finetuning (E2)**](#training-and-imagination-finetuning):
  offline adaptation, without collecting data in the test task (Figure 3).
- [**Zero-shot adaptation by planning (E1)**](#zero-shot-adaptation-by-planning): MCTS with the learned NeSy-WMs (Table 1).
- **Ablations**: NeSy-WMs [without neurosymbolic prediction](#ablations)
  (Figure 4) and [without a decoder](#decoder-free-ablation) (appendix).

## Setup

The experiments use Python 3.12 and PyTorch 2.8.  Run all commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

MiniWorld needs an OpenGL context. On a headless Linux machine with EGL, put
these variables in front of every MiniWorld command:

```bash
MINIWORLD_HEADLESS=1 PYOPENGL_PLATFORM=egl python ...
```

## Training and imagination finetuning 

Each run in this section covers both training and subsequent finetuning:

1. **Training**, from step 0 to 1M. 
2. **Offline finetuning** on the test task, from step 1M to 2M, counted in
   environment-step equivalents, i.e. performs the gradient updates it would perform if trained in the environment for 1M steps. The test environment is only used for periodic
   evaluation in this phase.

```bash
python training/train.py \
  --config-name experiments/finetuning/minigrid/small/nesy/fullsup \
  seed=0 device=cuda
```

Each command trains one model. To train several, repeat it with a different
`seed`; in the paper: seeds 0 to 4. Results may differ slightly across hardware.

`<env>` is `minigrid/small`, `minigrid/large`, `miniworld/small`,
`miniworld/large`, or `sokoban`:

| Method | Config, in `configs/experiments/` |
|---|---|
| NeSy-WM, full supervision (new AC) | `finetuning/<env>/nesy/fullsup` |
| NeSy-WM, partial supervision (new AC) | `finetuning/<env>/nesy/partialsup` |
| NeSy-WM, no supervision (new AC+R+C) | `finetuning/<env>/nesy/nosup` |
| Dreamer (new AC+R+C) | `finetuning/<env>/dreamer/heads` |
| Dreamer (WM unfrozen) | `finetuning/<env>/dreamer/unfrozen` |

Figure 3 shows the finetuning phase of these runs. In Figure 4, the
"sup. + pred.", "no sup.", and "Dreamer" curves are the training phase of the
`fullsup`, `nosup`, and `unfrozen` runs.

### Ablations

"NeSy-WM (no pred.)" in Figure 4 is Dreamer with an auxiliary head that predicts
the symbols, and with standard neural reward and continuation heads. In the paper, we used seeds 0 to 4. These runs
have no finetuning phase. 

```bash
python training/train.py \
  --config-name experiments/dreamersym/minigrid/small/fullsup \
  seed=0 device=cuda
```

Replace `minigrid/small` with `minigrid/large`, `miniworld/small`,
`miniworld/large`, or `sokoban`. The `partialsup` configs are the partially
supervised versions, which are not reported in the paper.

### Decoder-free ablation

These appendix runs have no finetuning phase. The configs are in
`configs/experiments/decoder/<env>/`. In the paper, we ran seeds 0 to 2.

| Method | Config |
|---|---|
| NeSy-WM (sup. + pred.) | `nesy/decoff` |
| NeSy-WM (no sup.) | `nesy/decoff_supoff` |
| NeSy-WM (no pred.) | `dreamer/decoff_sym` |
| Dreamer | `dreamer/decoff` |

### Outputs

Each run writes its files to
`outputs/<nesy-dreamer|dreamer>/<domain>/<hash>/`. The exact path is printed
at the start of the run, after `Weights`.

| File | Content |
|---|---|
| `*_task1.pt` | Checkpoint at the end of training, used for planning |
| `*_task2.pt` | Checkpoint at the end of finetuning |
| `*_eval_metrics.csv` | Periodic evaluations, every 5K steps |
| `*_train_metrics.csv` | Training episodes |
| `*_config.json` | Full configuration |

## Zero-shot adaptation by planning 

Planning uses the `*_task1.pt` checkpoints and needs no further training. It
uses 256 MCTS simulations per step and at most 100 steps per episode.

Set `CKPT` to the checkpoint of any training seed. The checkpoints of the other
seeds of the same method are found automatically, and all of them are evaluated.

```bash
CKPT=outputs/nesy-dreamer/minigrid/<hash>/<run_name>-sd0_task1.pt
```

Set `LAYOUTS` to the challenges of the environment (Easy, Medium, and Hard):

```bash
# MiniGrid-small
LAYOUTS="[{name:easy,agent_start_pos:[3,5],agent_start_dir:2,goal_pos:[1,5]},{name:medium,agent_start_pos:[5,5],agent_start_dir:2,goal_pos:[1,5]},{name:hard,agent_start_pos:[5,2],agent_start_dir:1,goal_pos:[1,5]}]"

# MiniGrid-large
LAYOUTS="[{name:easy,agent_start_pos:[5,8],agent_start_dir:2,goal_pos:[2,8]},{name:medium,agent_start_pos:[8,8],agent_start_dir:2,goal_pos:[2,8]},{name:hard,agent_start_pos:[8,4],agent_start_dir:1,goal_pos:[2,8]}]"

# MiniWorld-small and MiniWorld-large
LAYOUTS="[{name:easy,agent_start_pos:[0,2],agent_start_dir:2,goal_pos:[-2,2]},{name:medium,agent_start_pos:[2,2],agent_start_dir:2,goal_pos:[-2,2]},{name:hard,agent_start_pos:[2,0],agent_start_dir:1,goal_pos:[-2,2]}]"

# Sokoban
LAYOUTS="[{name:easy,player_pos:[3,3],box_positions:[[2,1],[2,3],[2,5]],goal_positions:[[2,1],[2,3],[1,5]]},{name:medium,player_pos:[3,3],box_positions:[[2,1],[2,3],[2,5]],goal_positions:[[2,1],[1,3],[1,5]]},{name:hard,player_pos:[3,3],box_positions:[[2,1],[2,3],[2,5]],goal_positions:[[1,1],[1,3],[1,5]]}]"
```

Then run the evaluation. `DOMAIN` is `minigrid`, `miniworld`, or `sokoban`; the
small or large version is read from the checkpoint. For example:

```bash
DOMAIN=minigrid

python evaluation/nesy_dreamer/eval_symbolic_mcts_generalization.py \
  --config-name eval/eval_symbolic_mcts_generalization_$DOMAIN \
  checkpoint="$CKPT" "layouts=$LAYOUTS" \
  episodes=5 output.root=eval_results/planning
```

`episodes` is the number of episodes per checkpoint and challenge.

Evaluation runs on the CPU by default; add `device=cuda:0` to use a GPU. To
evaluate a single checkpoint, add `checkpoint_discovery.enabled=false`. 

### Perfect simulator

This command plans with the perfect simulator on the test-time planning challenges in the paper:

```bash
python scripts/run_perfect_mcts.py --episodes 5 --output-root eval_results/perfect
```

Use `--env` and `--difficulty` to run only some of them, for example
`--env minigrid-small sokoban --difficulty hard`.
Config overrides such as `planner.num_simulations=64` can be added at the end.

## Citation

If you use this code, please cite our paper:

```bibtex
@inproceedings{tamassia2027towards,
  title     = {Towards Zero-Shot Task Transfer with Neurosymbolic World Models},
  author    = {Tamassia, Isidoro and De Smet, Lennert and Marra, Giuseppe},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027)},
  year      = {2027},
  note      = {To appear}
}
```

## Acknowledgments

The Dreamer implementation is based on the PyTorch implementation of
[R2-Dreamer](https://openreview.net/pdf?id=Je2QqXrcQq):

```bibtex
@inproceedings{morihira2026rdreamer,
  title     = {R2-Dreamer: Redundancy-Reduced World Models without Decoders or Augmentation},
  author    = {Naoki Morihira and Amal Nahar and Kartik Bharadwaj and Yasuhiro Kato and Akinobu Hayashi and Tatsuya Harada},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026}
}
```

The Sokoban environment uses
[gym-sokoban](https://github.com/mpSchrader/gym-sokoban),
included in `third_party/` under its MIT license.

## License

This code is released under the [MIT License](LICENSE). It includes code from
[R2-Dreamer](https://github.com/NM512/r2dreamer),
[gym-sokoban](third_party/gym-sokoban/LICENSE), and
[LaProp](optim/laprop.py), which are also under the MIT License.
