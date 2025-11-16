import numpy as np
import matplotlib.pyplot as plt
from game_environment import TomJerryEnv
from agent import QLearningAgent
import os


def train(config, ui=None):
    """
    Train the Q-Learning agent
    
    Args:
        config: Configuration dictionary
        ui: Optional UI object for visualization
    """
    # Create environment and agent
    env = TomJerryEnv(config['environment']['grid_size'],
                     config['environment']['max_steps'])
    
    agent = QLearningAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
        config=config['agent']
    )
    
    # Training parameters
    num_episodes = config['training']['episodes']
    save_frequency = config['training']['save_frequency']
    
    # Metrics
    rewards_history = []
    steps_history = []
    success_history = []
    epsilon_history = []
    
    print("Starting training...")
    print(f"Episodes: {num_episodes}")
    print(f"Grid Size: {config['environment']['grid_size']}")
    print(f"Learning Rate: {config['agent']['learning_rate']}")
    print(f"Discount Factor: {config['agent']['discount_factor']}")
    print("="*50)
    
    best_avg_reward = -float('inf')
    
    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done:
            # Select and perform action
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            
            # Learn from experience
            agent.learn(state, action, reward, next_state, done)
            
            # Update state and metrics
            state = next_state
            total_reward += reward
            steps += 1
            
            # Visualize if UI is provided
            if ui and episode % 10 == 0:
                ui.draw_game(env, episode, total_reward, steps, agent.epsilon)
                ui.clock.tick(30)
        
        # Decay exploration rate
        agent.decay_epsilon()
        
        # Record metrics
        rewards_history.append(total_reward)
        steps_history.append(steps)
        success = 1 if total_reward > 50 else 0
        success_history.append(success)
        epsilon_history.append(agent.epsilon)
        
        # Print progress
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            avg_steps = np.mean(steps_history[-100:])
            success_rate = np.mean(success_history[-100:]) * 100
            
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"  Avg Reward: {avg_reward:.2f}")
            print(f"  Avg Steps: {avg_steps:.2f}")
            print(f"  Success Rate: {success_rate:.1f}%")
            print(f"  Epsilon: {agent.epsilon:.3f}")
            print("-"*50)
            
            # Save best model
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                agent.save('saved_models/best_model.npy')
        
        # Save checkpoint
        if (episode + 1) % save_frequency == 0:
            agent.save(f'saved_models/checkpoint_{episode+1}.npy')
    
    print("\nTraining completed!")
    print(f"Best average reward: {best_avg_reward:.2f}")
    
    # Save final model
    agent.save('saved_models/final_model.npy')
    
    # Plot training metrics
    plot_training_results(rewards_history, steps_history, success_history, epsilon_history)
    
    return agent, rewards_history, steps_history


def plot_training_results(rewards, steps, successes, epsilons):
    """Plot training metrics"""
    episodes = range(1, len(rewards) + 1)
    
    # Calculate moving averages
    window = 100
    rewards_ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
    steps_ma = np.convolve(steps, np.ones(window)/window, mode='valid')
    success_ma = np.convolve(successes, np.ones(window)/window, mode='valid')
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Rewards
    axes[0, 0].plot(episodes, rewards, alpha=0.3, label='Episode Reward')
    axes[0, 0].plot(range(window, len(rewards)+1), rewards_ma, label=f'{window}-Episode Moving Avg', linewidth=2)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].set_title('Training Rewards')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Steps
    axes[0, 1].plot(episodes, steps, alpha=0.3, label='Episode Steps')
    axes[0, 1].plot(range(window, len(steps)+1), steps_ma, label=f'{window}-Episode Moving Avg', linewidth=2)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].set_title('Steps per Episode')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Success Rate
    axes[1, 0].plot(range(window, len(successes)+1), success_ma * 100, linewidth=2)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Success Rate (%)')
    axes[1, 0].set_title('Success Rate (Moving Average)')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim([0, 105])
    
    # Epsilon Decay
    axes[1, 1].plot(episodes, epsilons, linewidth=2)
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Epsilon')
    axes[1, 1].set_title('Exploration Rate (Epsilon)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/training_results.png', dpi=300, bbox_inches='tight')
    print("Training plots saved to 'plots/training_results.png'")
    plt.close()


if __name__ == "__main__":
    import yaml
    
    # Load configuration
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create directories
    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    
    # Train agent
    train(config)
