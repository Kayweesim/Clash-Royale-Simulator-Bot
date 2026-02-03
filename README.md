1. **Clone the repository**

git clone https://github.com/samdickson22/clash-simulator.git
cd clash-simulator
2. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 📁 Project Structure

```
clash-simulator/
├── src/clasher/           # Core engine source code
│   ├── engine.py          # Main battle engine
│   ├── battle.py          # Battle management
│   ├── arena.py           # Arena and positioning
│   ├── gym_env.py         # Gymnasium environment
│   ├── cards/             # Card implementations
│   ├── mechanics/         # Game mechanics
│   └── effects/           # Visual and game effects
├── scripts/               # Utility scripts
├── models/                # Trained model storage
├── logs/                  # Training logs and metrics
├── reports/               # Analysis reports and documentation
├── analyze_decks.py       # Deck analysis tool
├── train_example.py       # RL training example
├── visualize_battle.py    # Battle visualizer
├── random_battle.py       # Random battle generator
├── gamedata.json          # Official game data
├── decks.json             # Deck configurations
└── requirements.txt       # Python dependencies
```

## 🛠️ Tools & Scripts

### Visualization

- **`visualize_battle.py`** - Real-time battle visualization with pygame

### Training

- **`train_example.py`** - Complete PPO training pipeline with Stable-Baselines3
  - Multi-environment parallel training with SubprocVecEnv
  - Automatic model versioning and checkpoint management
  - Custom reward shaping for elixir management and strategic play
  - Configurable hyperparameters (learning rate, batch size, network architecture)
  - Built-in evaluation callbacks and performance monitoring
  - Model persistence with automatic numbering (PPO_1, PPO_2, etc.)

- **Training Features:**
  - Gymnasium-compatible environment wrapper
  - Real-time tensorboard logging
  - Episode-based reward tracking
  - Automatic model saving at specified intervals
  - Multi-core CPU training support
## � Getting Started

### Quick Start Training
```bash
# Install dependencies
pip install -r requirements.txt

# Run basic training session
python train_example.py

# Visualize trained agent
python visualize_agent.py --model models/clash_ppo/PPO_1.zip
```

### Analysis Tools
```bash
# Run random battles for testing
python random_battle.py

# Visualize live battles
python visualize_battle.py
```


### 🏗️ Research & Development Context
This repository represents a comprehensive reinforcement learning extension of the clash-simulator engine. While leveraging the robust physics and game mechanics from the original implementation, this project contributes significant AI/ML research components:

**🧠 AI/ML Contributions (Original Research):**
- **Gymnasium Integration:** Custom environment wrapper (`src/clasher/gym_env.py`) bridging the simulator with modern RL frameworks
- **PPO Training Pipeline:** Complete implementation using Stable-Baselines3 with parallel processing and automatic model management
- **Reward Engineering:** Sophisticated reward shaping system encouraging strategic behaviors:
  - Elixir advantage optimization
  - Tower damage differential rewards
  - Unit synergy and positioning bonuses
  - Long-term strategic thinking incentives
- **Performance Analysis:** Comprehensive metrics tracking and evaluation systems
- **Automated Deck Analysis:** Statistical analysis tools for meta evaluation and strategy assessment

**🎮 Foundation Components (Original Simulator):**
- Core battle physics engine and unit interactions
- Comprehensive card database with official game statistics
- Arena mechanics and collision detection systems
- Visual rendering and real-time battle simulation

**🔬 Technical Innovation:**
- Multi-environment parallel training with optimized resource utilization
- Custom observation space design for strategic decision making
- Advanced action masking for valid move enforcement
- Tensorboard integration for training visualization and analysis

### 📝 License
This project is licensed under the MIT License. This license covers both the original engine components and the new reinforcement learning extensions. See the LICENSE file for the full legal text.

### 🙏 Acknowledgments
This project would not be possible without the foundational work of the open-source community:

Original Simulator: This project is built upon the clash-simulator engine developed by samdickson22. We are grateful for their robust implementation of the game's core physics, card stats, and arena logic.

Game Data: Based on official Clash Royale mechanics and community-driven balancing data found in gamedata.json.

RL Framework: Uses Stable-Baselines3 and Gymnasium to facilitate reinforcement learning capabilities.

Key Improvements Made:
Direct Linking: Added a direct link to samdickson22’s repository as a sign of professional integrity.

Architectural Separation: The "Research & Development Context" section ensures that recruiters know you built the AI/RL parts (the gym_env, training logic, and reward shaping) while using the existing simulator as a tool.

Specific Attribution: Explicitly mentioned that the "physics engine," "card stats," and "arena logic" are the parts credited to the original author.

