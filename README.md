# Cartpole

The inverted pendulum is a foundational problem in classical control theory. 
With advancements in machine learning and artificial intelligence, a traditional PID/LQR controller can be replaced by a reinforcement learning (RL) agents capable of learning complex behaviors.

## Overview

This project utilizes NVIDIA's **Isaac Lab** framework, built on top of Isaac Sim, specifically for robot learning workflows including reinforcement learning.
This repo contains implementations of:
- **Double Inverted Pendulum**: Balance two poles on a moving cart
- **Triple Inverted Pendulum**: Balance three poles on a moving cart

The goal of this project is to learn and gain exposure to Isaac Sim, Isaac Lab, and basic principles of reinforcement learning such as:
- PPO Algorithm
- Curriculum Learning strategies for complex tasks (triple inverted pendulum)
- Rewards policy structure

Currently working on:
Triple Inverted Pendulum

## Setup
### 1. Install Isaac Sim and Isaac Lab 
Follow [NVIDIA's Isaac Lab/Isaac Sim installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html)
For Windows:
```
# Create a virtual environment
python3.11 -m venv env_isaaclab # You can use whatever naming convention you prefer

# Activate environment
env_isaaclab\Scripts\activate

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com # Isaac sim pip packages

pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128 # CUDA-enabled PyTorch Build 

# Verify
isaacsim

# Clone Isaac Lab repo
git clone https://github.com/isaac-sim/IsaacLab.git

# Installation
isaaclab.bat --install :: or "isaaclab.bat -i"

# Verify Installation
# Option 1
isaaclab.bat -p scripts\tutorials\00_sim\create_empty.py
# Option 2
python scripts\tutorials\00_sim\create_empty.py
```

### 2. Clone this repository
```
git clone https://github.com/griff-p/cartpole.git
```

### 3. Install Cartpole Extensions
# Double Pendulum
```
cd cartpole_double\cartpole_double\source\cartpole_double 
pip install -e .
```
# Triple Pendulum
```
cd cartpole_triple\cartpole_triple\source\cartpole_triple
pip install -e .
```

### 4. To train run
```
python scripts/skrl/train.py --task=Template-Cartpole-Double-v0 # For double pendulum
# or
python scripts/skrl/train.py --task=Template-Cartpole-Triple v0 # For triple pendulum
```

### 5. To run the policy
```
python scripts/skrl/play.py --task=Template-Cartpole-Double-v0 # For double pendulum
# or
python scripts/skrl/play.py --task=Template-Cartpole-Triple v0 # For triple pendulum
# note, add "--num_envs=1" if you only wish to see one cartpole balancing, add "--device=cpu" if you want to add force to the cart by shift clicking
```

## References
- [Isaac Lab Documentation](https://isaac-sim.github.io/IsaacLab/)

## Acknowledgments

- NVIDIA Isaac Lab team for the simulation framework
- SKRL library for RL implementation
