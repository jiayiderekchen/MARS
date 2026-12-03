# MARS: A Meta-Adaptive Reinforcement Learning Framework for Risk-Aware Multi-Agent Portfolio Management

## 🚀 Overview

We introduce the source code of our paper "[MARS: A Meta-Adaptive Reinforcement Learning Framework for Risk-Aware Multi-Agent Portfolio Management](https://arxiv.org/pdf/2508.01173?)". 

![Preview](images/MARS_framework_5.5.drawio.png)

The MARS framework architecture. The system processes the Market State ($s_t$) through two parallel components. The Meta-Adaptive Controller (MAC) produces agent weights ($w_t$), while the Heterogeneous Agent Ensemble (HAE) generates proposed actions ($a_t^i$). These outputs are aggregated and passed through a Risk Management Overlay to produce the final executed action ($A'_t$).

## 🏗️ Key Features

- **Hierarchical Two-Tiered Architecture**: Implements a high-level Meta-Adaptive Controller (MAC) that learns to dynamically orchestrate a low-level ensemble of trading agents, allowing the system to adapt its strategy to different market regimes (bull vs. bear).
- **Heterogeneous Agent Ensemble (HAE)**: Moves beyond a single-agent paradigm by employing an ensemble of agents, each with a unique and explicit risk profile (e.g., conservative, aggressive). This leverages behavioral diversity for more robust decision-making.
- **Explicit Risk Management with Safety-Critic**: Each agent is equipped with a dedicated Safety-Critic network. This allows risk to be proactively managed as part of the learning objective, rather than being a reactive penalty, leading to superior capital preservation.
- **State-of-the-Art Performance**: Achieves superior risk-adjusted returns compared to established DRL baselines. Demonstrates exceptional performance in minimizing drawdowns and volatility, particularly during bear markets.
- **Modular and Extensible**: The framework is designed with modular components, allowing for easy experimentation with different numbers of agents, risk profiles, and meta-controller strategies.

## Included Test Scenario

The public repository includes the DJI 2024 scenario only:

- training: 2018-01-01 to 2022-12-31
- validation: 2023-01-01 to 2023-12-31
- test: 2024-01-01 to 2024-12-31
- baseline: DJI index data

Other scenarios used in extended experiments are not bundled in this repository. Researchers who need additional scenarios can contact the author or prepare/download the corresponding datasets themselves.


## 🛠️ Installation


### Setup

1. Clone the repository:
```bash
git clone https://github.com/jiayiderekchen/MARS.git
cd MARS
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. **DJI 2024 data is included**: The repository includes the pre-processed DJI 2024 training, validation, and test split, DJI baseline data, and stock-universe configuration files.

## 🚀 Quick Start

### Step 1: Train the Model

```bash
python main.py --mode train 
```

### Step 2: Evaluate Performance

```bash
python main.py --mode test
```

In a fresh clone, this command loads the bundled DJI 2024 checkpoint at
`checkpoints/dji2024_seed123_ep130/`.

In a local evaluation on the bundled DJI 2024 data, this checkpoint (seed 123, episode 130) produced a Sharpe ratio of 2.16436.
Table 2 of the paper reports 2.84 for the seed-42 run.

### Step 3: Train and Test Together

```bash
python main.py --mode both
```

The default training configuration is set for the corrected DJI 2024 run: seed 123, 200 training episodes, and automatic validation-only BMID checkpoint selection over episodes 100-200. From-scratch reinforcement-learning training is stochastic, so exact metrics may vary. For exact checkpoint-level reproduction, use `python main.py --mode test`, which evaluates the bundled checkpoint unless a local `result/bmid_selected_checkpoint.json` exists.


## 📖 Citation

If you use MARS in your research, please cite:

```bibtex
@inproceedings{chen2026mars,
  title={MARS: A Meta-Adaptive Reinforcement Learning Framework for Risk-Aware Multi-Agent Portfolio Management},
  author={Chen, Jiayi and Li, Jing and Wang, Guiling},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={24},
  pages={20092--20099},
  year={2026}
}
```
