import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from matplotlib.animation import FuncAnimation
from utils import moving_average


class Visualizer:
    """Visualization tools for training and evaluation"""
    
    def __init__(self, save_dir='plots'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        sns.set_style("whitegrid")
    
    def plot_training_progress(self, metrics_logger, window=100):
        """Plot comprehensive training progress"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Training Progress Dashboard', fontsize=16, fontweight='bold')
        
        episodes = metrics_logger.metrics['episodes']
        rewards = metrics_logger.metrics['rewards']
        steps = metrics_logger.metrics['steps']
        success = metrics_logger.metrics['success']
        epsilon = metrics_logger.metrics['epsilon']
        
        # Plot 1: Rewards with moving average
        axes[0, 0].plot(episodes, rewards, alpha=0.3, color='blue', label='Raw')
        if len(rewards) >= window:
            ma = moving_average(rewards, window)
            axes[0, 0].plot(episodes[window-1:], ma, color='darkblue', 
                           linewidth=2, label=f'{window}-MA')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Steps per episode
        axes[0, 1].plot(episodes, steps, alpha=0.3, color='green', label='Raw')
        if len(steps) >= window:
            ma = moving_average(steps, window)
            axes[0, 1].plot(episodes[window-1:], ma, color='darkgreen', 
                           linewidth=2, label=f'{window}-MA')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Steps')
        axes[0, 1].set_title('Steps per Episode')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Success rate
        if len(success) >= window:
            success_ma = moving_average(success, window) * 100
            axes[0, 2].plot(episodes[window-1:], success_ma, color='red', linewidth=2)
            axes[0, 2].fill_between(episodes[window-1:], 0, success_ma, alpha=0.3, color='red')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Success Rate (%)')
        axes[0, 2].set_title('Success Rate (Moving Average)')
        axes[0, 2].set_ylim([0, 105])
        axes[0, 2].grid(True, alpha=0.3)
        
        # Plot 4: Epsilon decay
        axes[1, 0].plot(episodes, epsilon, color='purple', linewidth=2)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].set_title('Exploration Rate (ε)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 5: Reward distribution
        recent_rewards = rewards[-min(500, len(rewards)):]
        axes[1, 1].hist(recent_rewards, bins=30, color='orange', alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(np.mean(recent_rewards), color='red', linestyle='--', 
                          linewidth=2, label=f'Mean: {np.mean(recent_rewards):.1f}')
        axes[1, 1].set_xlabel('Reward')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Recent Reward Distribution')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Plot 6: Learning efficiency
        if len(rewards) >= window:
            efficiency = []
            for i in range(window, len(rewards)):
                avg_reward = np.mean(rewards[i-window:i])
                avg_steps = np.mean(steps[i-window:i])
                eff = avg_reward / (avg_steps + 1)  # Avoid division by zero
                efficiency.append(eff)
            
            axes[1, 2].plot(episodes[window:], efficiency, color='brown', linewidth=2)
            axes[1, 2].set_xlabel('Episode')
            axes[1, 2].set_ylabel('Efficiency (Reward/Steps)')
            axes[1, 2].set_title('Learning Efficiency')
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, 'training_dashboard.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training dashboard saved to {save_path}")
        plt.close()
    
    def plot_q_value_heatmap(self, agent, grid_size):
        """Plot Q-value heatmap"""
        q_grid = np.zeros((grid_size, grid_size))
        count_grid = np.zeros((grid_size, grid_size))
        
        for state_key, q_values in agent.q_table.items():
            tom_x, tom_y = int(state_key[0]), int(state_key[1])
            if tom_x < grid_size and tom_y < grid_size:
                q_grid[tom_x, tom_y] += np.max(q_values)
                count_grid[tom_x, tom_y] += 1
        
        mask = count_grid > 0
        q_grid[mask] = q_grid[mask] / count_grid[mask]
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(q_grid, annot=True, fmt='.1f', cmap='RdYlGn', 
                   cbar_kws={'label': 'Max Q-Value'}, linewidths=0.5)
        plt.title('Average Maximum Q-Values by Tom Position', fontsize=14, fontweight='bold')
        plt.xlabel('Column', fontsize=12)
        plt.ylabel('Row', fontsize=12)
        
        save_path = os.path.join(self.save_dir, 'q_value_heatmap.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Q-value heatmap saved to {save_path}")
        plt.close()
    
    def plot_policy_arrows(self, agent, grid_size, jerry_pos=None):
        """Visualize learned policy with arrows"""
        fig, ax = plt.subplots(figsize=(12, 12))
        
        # Create grid
        for i in range(grid_size + 1):
            ax.axhline(i, color='gray', linewidth=0.5)
            ax.axvline(i, color='gray', linewidth=0.5)
        
        # Action to direction mapping
        action_to_arrow = {
            0: (0, -0.3),   # Up
            1: (0, 0.3),    # Down
            2: (-0.3, 0),   # Left
            3: (0.3, 0)     # Right
        }
        
        # Plot policy arrows
        for state_key, q_values in agent.q_table.items():
            tom_x, tom_y = int(state_key[0]), int(state_key[1])
            jerry_x, jerry_y = int(state_key[2]), int(state_key[3])
            
            if tom_x < grid_size and tom_y < grid_size:
                best_action = np.argmax(q_values)
                dx, dy = action_to_arrow[best_action]
                
                ax.arrow(tom_y + 0.5, tom_x + 0.5, dx, dy,
                        head_width=0.15, head_length=0.1, 
                        fc='blue', ec='blue', alpha=0.6)
        
        # Mark Jerry position if provided
        if jerry_pos is not None:
            circle = plt.Circle((jerry_pos[1] + 0.5, jerry_pos[0] + 0.5), 
                              0.3, color='red', alpha=0.7)
            ax.add_patch(circle)
            ax.text(jerry_pos[1] + 0.5, jerry_pos[0] + 0.5, 'J', 
                   ha='center', va='center', fontsize=12, fontweight='bold', color='white')
        
        ax.set_xlim([0, grid_size])
        ax.set_ylim([0, grid_size])
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.set_title('Learned Policy (Action Arrows)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Column', fontsize=12)
        ax.set_ylabel('Row', fontsize=12)
        
        save_path = os.path.join(self.save_dir, 'policy_arrows.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Policy arrows saved to {save_path}")
        plt.close()
    
    def plot_action_distribution(self, agent):
        """Plot distribution of actions in Q-table"""
        action_counts = np.zeros(agent.action_size)
        
        for q_values in agent.q_table.values():
            best_action = np.argmax(q_values)
            action_counts[best_action] += 1
        
        action_labels = ['Up', 'Down', 'Left', 'Right']
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(action_labels, action_counts, color=colors, alpha=0.8, edgecolor='black')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.xlabel('Action', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Distribution of Best Actions in Policy', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        
        save_path = os.path.join(self.save_dir, 'action_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Action distribution saved to {save_path}")
        plt.close()
    
    def create_comparison_plot(self, experiments):
        """Compare multiple training runs"""
        plt.figure(figsize=(15, 5))
        
        for i, (name, metrics) in enumerate(experiments.items()):
            rewards = metrics['rewards']
            ma = moving_average(rewards, 100)
            
            plt.plot(range(len(ma)), ma, label=name, linewidth=2, alpha=0.8)
        
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Average Reward (100-episode MA)', fontsize=12)
        plt.title('Training Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        save_path = os.path.join(self.save_dir, 'comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
        plt.close()
