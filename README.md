# Tom & Jerry Reinforcement Learning Project 🐱🐭

A beginner-friendly reinforcement learning project using Q-Learning algorithm to train an AI agent (Tom) to catch Jerry in a grid-based environment.


## 🎯 Game Description

- **Tom (Agent)**: The cat trying to catch Jerry
- **Jerry (Target)**: Moves randomly or follows patterns
- **Goal**: Train Tom to catch Jerry in minimum steps
- **Environment**: Grid-based world with obstacles

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository
```bash
git clone https://github.com/pooyabrz/Tom-and-Jerry-using-RL
cd Tom-Jerry

### Step 2: Create Virtual Environment (Recommended)
bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate

### Step 3: Install Dependencies
bash
pip install -r requirements.txt

## 📦 Project Structure


Tom-Jerry/
│
├── main.py                 # Main entry point with UI
├── game_environment.py     # Game environment (OpenAI Gym style)
├── agent.py               # Q-Learning agent implementation
├── utils.py               # Helper functions
├── train.py               # Training script
├── visualize.py           # Visualization tools
├── requirements.txt       # Python dependencies
├── README.md             # This file
│
├── configs/
│   └── config.yaml       # Configuration parameters
│
├── saved_models/         # Trained model storage
│
└── docs/
├── theory.md         # RL theory explanation
└── tutorial.md       # Step-by-step tutorial

## 🚀 Quick Start

### Option 1: Interactive Menu
bash
python main.py
Then select from the menu:
1. Train a new agent
2. Watch a pre-trained agent
3. Play manually (control Tom yourself)
4. Exit

### Option 2: Command Line Training
bash
python train.py --episodes 1000 --render

### Option 3: Evaluate Trained Model
bash
python main.py --mode evaluate --model saved_models/best_model.pkl

## 🎮 How to Play Manually

1. Run: `python main.py --mode play`
2. Use arrow keys to control Tom
3. Try to catch Jerry in minimum steps!

## 📊 Configuration Parameters

Edit `configs/config.yaml`:

yaml
environment:
  grid_size: 10          # Size of the game grid
  max_steps: 100        # Maximum steps per episode
  
agent:
  learning_rate: 0.1    # Alpha (α): How fast the agent learns
  discount_factor: 0.95 # Gamma (γ): Importance of future rewards
  epsilon_start: 1.0    # Initial exploration rate
  epsilon_end: 0.01     # Final exploration rate
  epsilon_decay: 0.995  # Decay rate for exploration

training:
  episodes: 1000        # Number of training episodes
  save_frequency: 100   # Save model every N episodes

## 📈 Understanding the Results

### Training Metrics
- **Episode Reward**: Total reward in one game (higher is better)
- **Steps to Goal**: Number of moves to catch Jerry (lower is better)
- **Success Rate**: Percentage of episodes where Tom catches Jerry

### Visualization
The training script generates plots showing:
- Reward over episodes
- Average steps to goal
- Exploration rate (epsilon) decay

## 🔧 Troubleshooting

### Common Issues

**Issue**: Agent doesn't learn / reward stays flat
- **Solution**: Increase learning rate or check reward function

**Issue**: Agent gets stuck in local optimum
- **Solution**: Increase epsilon (exploration) or restart training

**Issue**: Training is too slow
- **Solution**: Reduce grid size or max_steps
