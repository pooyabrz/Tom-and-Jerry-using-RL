import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import deque
import json
import os


class MetricsLogger:
    """Logger for training metrics"""
    
    def __init__(self, log_dir='logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.metrics = {
            'episodes': [],
            'rewards': [],
            'steps': [],
            'success': [],
            'epsilon': [],
            'q_values': []
        }
    
    def log(self, episode, reward, steps, success, epsilon, avg_q_value=0):
        """Log episode metrics"""
        self.metrics['episodes'].append(episode)
        self.metrics['rewards'].append(reward)
        self.metrics['steps'].append(steps)
        self.metrics['success'].append(success)
        self.metrics['epsilon'].append(epsilon)
        self.metrics['q_values'].append(avg_q_value)
    
    def save(self, filename='metrics.json'):
        """Save metrics to JSON file"""
        filepath = os.path.join(self.log_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=4)
        print(f"Metrics saved to {filepath}")
    
    def load(self, filename='metrics.json'):
        """Load metrics from JSON file"""
        filepath = os.path.join(self.log_dir, filename)
        try:
            with open(filepath, 'r') as f:
                self.metrics = json.load(f)
            print(f"Metrics loaded from {filepath}")
        except FileNotFoundError:
            print(f"No metrics file found at {filepath}")
    
    def get_summary(self, window=100):
        """Get summary statistics"""
        if len(self.metrics['rewards']) < window:
            window = len(self.metrics['rewards'])
        
        recent_rewards = self.metrics['rewards'][-window:]
        recent_steps = self.metrics['steps'][-window:]
        recent_success = self.metrics['success'][-window:]
        
        summary = {
            'total_episodes': len(self.metrics['episodes']),
            'avg_reward': np.mean(recent_rewards),
            'avg_steps': np.mean(recent_steps),
            'success_rate': np.mean(recent_success) * 100,
            'best_reward': max(self.metrics['rewards']),
            'current_epsilon': self.metrics['epsilon'][-1] if self.metrics['epsilon'] else 0
        }
        
        return summary


class ReplayBuffer:
    """Experience replay buffer for improved training"""
    
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample random batch from buffer"""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.buffer[i] for i in indices])
        
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
    
    def __len__(self):
        return len(self.buffer)


def moving_average(data, window=100):
    """Calculate moving average"""
    if len(data) < window:
        window = len(data)
    return np.convolve(data, np.ones(window)/window, mode='valid')


def plot_heatmap(q_table, grid_size, save_path='plots/q_value_heatmap.png'):
    """Plot Q-value heatmap for visualization"""
    # Create grid for average Q-values
    q_grid = np.zeros((grid_size, grid_size))
    count_grid = np.zeros((grid_size, grid_size))
    
    for state_key, q_values in q_table.items():
        tom_x, tom_y = int(state_key[0]), int(state_key[1])
        if tom_x < grid_size and tom_y < grid_size:
            q_grid[tom_x, tom_y] += np.max(q_values)
            count_grid[tom_x, tom_y] += 1
    
    # Average Q-values
    mask = count_grid > 0
    q_grid[mask] = q_grid[mask] / count_grid[mask]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(q_grid, annot=True, fmt='.1f', cmap='YlOrRd', 
                cbar_kws={'label': 'Max Q-Value'})
    plt.title('Average Maximum Q-Values by Position')
    plt.xlabel('Column')
    plt.ylabel('Row')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Q-value heatmap saved to {save_path}")


def calculate_manhattan_distance(pos1, pos2):
    """Calculate Manhattan distance between two positions"""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def get_optimal_path(start, goal, obstacles, grid_size):
    """Simple A* pathfinding for optimal path calculation"""
    from heapq import heappush, heappop
    
    def heuristic(pos):
        return calculate_manhattan_distance(pos, goal)
    
    open_set = []
    heappush(open_set, (0, tuple(start)))
    came_from = {}
    g_score = {tuple(start): 0}
    
    while open_set:
        _, current = heappop(open_set)
        
        if current == tuple(goal):
            # Reconstruct path
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path
        
        # Check neighbors
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (current[0] + dx, current[1] + dy)
            
            # Check bounds
            if not (0 <= neighbor[0] < grid_size and 0 <= neighbor[1] < grid_size):
                continue
            
            # Check obstacles
            if any(np.array_equal(neighbor, obs) for obs in obstacles):
                continue
            
            tentative_g = g_score[current] + 1
            
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor)
                heappush(open_set, (f_score, neighbor))
    
    return []  # No path found


def print_training_summary(metrics_logger):
    """Print formatted training summary"""
    summary = metrics_logger.get_summary()
    
    print("\n" + "="*60)
    print(" "*20 + "TRAINING SUMMARY")
    print("="*60)
    print(f"Total Episodes:        {summary['total_episodes']}")
    print(f"Average Reward:        {summary['avg_reward']:.2f}")
    print(f"Average Steps:         {summary['avg_steps']:.2f}")
    print(f"Success Rate:          {summary['success_rate']:.1f}%")
    print(f"Best Reward:           {summary['best_reward']:.2f}")
    print(f"Final Epsilon:         {summary['current_epsilon']:.4f}")
    print("="*60 + "\n")


def save_config(config, filepath='configs/config.yaml'):
    """Save configuration to YAML file"""
    import yaml
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Configuration saved to {filepath}")


def load_config(filepath='configs/config.yaml'):
    """Load configuration from YAML file"""
    import yaml
    try:
        with open(filepath, 'r') as f:
            config = yaml.safe_load(f)
        print(f"Configuration loaded from {filepath}")
        return config
    except FileNotFoundError:
        print(f"No config file found at {filepath}, using defaults")
        return None


def create_gif(image_folder, output_path='animation.gif', duration=100):
    """Create GIF from saved frames"""
    try:
        from PIL import Image
        import glob
        
        frames = []
        imgs = sorted(glob.glob(f"{image_folder}/*.png"))
        
        for img_path in imgs:
            frames.append(Image.open(img_path))
        
        if frames:
            frames[0].save(output_path, format='GIF', append_images=frames[1:],
                          save_all=True, duration=duration, loop=0)
            print(f"GIF created at {output_path}")
        else:
            print("No frames found to create GIF")
    except ImportError:
        print("PIL/Pillow not installed. Cannot create GIF.")
