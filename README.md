# CartPole DQN — Deep Q-Learning on CartPole-v1

Course project for Computational Cognitive Science (Fall 2026).

A Deep Q-Network is trained to balance the pole on a cart (CartPole-v1). The
episode reward is the number of steps the pole stays up, with a ceiling of 500.
The final agent, evaluated greedily on 100 fresh episodes, averages **500.0**
steps and reaches the full 500-step ceiling in **100 of 100** episodes, against a
random-policy baseline of **21.6**.

## Contents

| Path | What it is |
| --- | --- |
| `CartPole_Project.ipynb` | The executed notebook: all six stages, with the outputs the report quotes. |
| `dqn_agent.py` | Standalone module with the replay buffer, the Q-network and the training-loop skeleton (Stage 2 deliverable, with the task sheet's `step` bug fixed). |
| `report/CartPole_Report.pdf` | The written report (17 pages). |
| `report/CartPole_Report.docx` | Editable source of the same report. |
| `figures/` | The seven figures the notebook produces. |
| `cartpole_agent.gif` | A full 500-step episode recorded from the trained agent (seed 0). |

## Notebook stages

1. **Environment setup** — CartPole-v1, the MDP, the random baseline.
2. **Agent components** — replay buffer, Q-network, training-loop skeleton.
3. **Full DQN** — target network, double estimation, validation on a held-out environment, best-checkpoint selection.
4. **Visualisation** — learning curves, validation trajectory, policy map, save/load, final evaluation, GIF.
5. **Experiments** — hyperparameter sweep (learning rate × width × buffer), architecture comparison, exploration schedules, plain versus double DQN.
6. **Results summary** and the cognitive-science connections.

## Figures

| Figure | File |
| --- | --- |
| Random baseline | `figures/fig_01_random_baseline.png` |
| Learning curves (train and validation) | `figures/fig_02_learning_curves.png` |
| Policy map at zero velocities | `figures/fig_03_policy_map.png` |
| Hyperparameter sweep | `figures/fig_04_hyperparameter_sweep.png` |
| Architecture comparison | `figures/fig_05_architecture_comparison.png` |
| Exploration schedules | `figures/fig_06_exploration_schedules.png` |
| Plain versus double DQN | `figures/fig_07_plain_vs_double_dqn.png` |

## Headline numbers

- Final agent, 100 greedy episodes: mean 500.0, median 500.0, 100/100 at the 500-step ceiling.
- Random baseline, 100 episodes: mean 21.6.
- Main run, three seeds: two reach the target, one does not — the shipped model is a named best-validation checkpoint, not an average.
- Policy map at zero velocities: the lean rule holds in 72.8% of cells; greedy action is unique in 100% of cells; 99.5% left/right symmetry; 97.0% agreement with the analytic lean rule.
- Plain versus double DQN at equal budget: the plain target meets the 475 criterion on none of three seeds; the double target meets it on two.

## Running it

```
pip install "gymnasium[classic-control]" torch matplotlib pillow
jupyter notebook CartPole_Project.ipynb
```

The notebook is deterministic given its seeds; the Stage 5 sweeps are the slow
part (they are cached inside the notebook run).
