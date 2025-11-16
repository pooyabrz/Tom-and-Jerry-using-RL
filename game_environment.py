import numpy as np
import gym
from gym import spaces


class TomJerryEnv(gym.Env):
    """
    Tom & Jerry Game Environment
    
    Tom (agent) tries to catch Jerry (target) in a grid world with obstacles.
    """
    
    def __init__(self, grid_size=10, max_steps=100):
        super(TomJerryEnv, self).__init__()
        
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.current_step = 0
        
        # Define action and observation space
        # Actions: 0=Up, 1=Down, 2=Left, 3=Right
        self.action_space = spaces.Discrete(4)
        
        # Observation: [tom_x, tom_y, jerry_x, jerry_y]
        self.observation_space = spaces.Box(
            low=0, high=grid_size-1, shape=(4,), dtype=np.float32
        )
        
        # Initialize positions
        self.tom_pos = None
        self.jerry_pos = None
        self.obstacles = []
        
        self.reset()
    
    def reset(self):
        """Reset the environment to initial state"""
        self.current_step = 0
        
        # Random initial positions
        self.tom_pos = np.array([0, 0])
        self.jerry_pos = np.array([
            np.random.randint(self.grid_size//2, self.grid_size),
            np.random.randint(self.grid_size//2, self.grid_size)
        ])
        
        # Generate random obstacles
        self.obstacles = []
        num_obstacles = self.grid_size // 2
        for _ in range(num_obstacles):
            obs = np.array([
                np.random.randint(0, self.grid_size),
                np.random.randint(0, self.grid_size)
            ])
            # Make sure obstacle is not on Tom or Jerry
            if not (np.array_equal(obs, self.tom_pos) or np.array_equal(obs, self.jerry_pos)):
                self.obstacles.append(obs)
        
        return self._get_observation()
    
    def _get_observation(self):
        """Get current observation"""
        return np.concatenate([self.tom_pos, self.jerry_pos]).astype(np.float32)
    
    def step(self, action):
        """
        Execute one step in the environment
        
        Args:
            action: 0=Up, 1=Down, 2=Left, 3=Right
            
        Returns:
            observation, reward, done, info
        """
        self.current_step += 1
        
        # Store old position
        old_pos = self.tom_pos.copy()
        
        # Execute action
        if action == 0:  # Up
            self.tom_pos[0] = max(0, self.tom_pos[0] - 1)
        elif action == 1:  # Down
            self.tom_pos[0] = min(self.grid_size - 1, self.tom_pos[0] + 1)
        elif action == 2:  # Left
            self.tom_pos[1] = max(0, self.tom_pos[1] - 1)
        elif action == 3:  # Right
            self.tom_pos[1] = min(self.grid_size - 1, self.tom_pos[1] + 1)
        
        # Check if hit obstacle
        hit_obstacle = any(np.array_equal(self.tom_pos, obs) for obs in self.obstacles)
        if hit_obstacle:
            self.tom_pos = old_pos  # Revert position
            reward = -5
            done = False
        # Check if caught Jerry
        elif np.array_equal(self.tom_pos, self.jerry_pos):
            reward = 100
            done = True
        # Check if max steps reached
        elif self.current_step >= self.max_steps:
            reward = -10
            done = True
        # Normal step
        else:
            # Calculate distance-based reward
            old_distance = np.linalg.norm(old_pos - self.jerry_pos)
            new_distance = np.linalg.norm(self.tom_pos - self.jerry_pos)
            
            if new_distance < old_distance:
                reward = 1  # Moving closer
            else:
                reward = -1  # Moving away
            
            done = False
        
        # Move Jerry randomly (simple behavior)
        if np.random.random() < 0.3 and not done:
            jerry_action = np.random.randint(0, 4)
            old_jerry = self.jerry_pos.copy()
            
            if jerry_action == 0:
                self.jerry_pos[0] = max(0, self.jerry_pos[0] - 1)
            elif jerry_action == 1:
                self.jerry_pos[0] = min(self.grid_size - 1, self.jerry_pos[0] + 1)
            elif jerry_action == 2:
                self.jerry_pos[1] = max(0, self.jerry_pos[1] - 1)
            elif jerry_action == 3:
                self.jerry_pos[1] = min(self.grid_size - 1, self.jerry_pos[1] + 1)
            
            # Revert if Jerry hits obstacle
            if any(np.array_equal(self.jerry_pos, obs) for obs in self.obstacles):
                self.jerry_pos = old_jerry
        
        observation = self._get_observation()
        info = {'steps': self.current_step}
        
        return observation, reward, done, info
    
    def render(self, mode='human'):
        """Render the environment (console output)"""
        if mode == 'human':
            grid = np.full((self.grid_size, self.grid_size), '.', dtype=str)
            
            # Place obstacles
            for obs in self.obstacles:
                grid[obs[0], obs[1]] = '#'
            
            # Place Jerry
            grid[self.jerry_pos[0], self.jerry_pos[1]] = 'J'
            
            # Place Tom
            grid[self.tom_pos[0], self.tom_pos[1]] = 'T'
            
            print("\n" + "="*30)
            for row in grid:
                print(" ".join(row))
            print("="*30 + "\n")
