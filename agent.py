import numpy as np
import pickle


class QLearningAgent:
    """
    Q-Learning Agent for Tom & Jerry game
    
    Uses Q-Learning algorithm to learn optimal policy.
    """
    
    def __init__(self, state_size, action_size, config):
        """
        Initialize Q-Learning Agent
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            config: Configuration dictionary with hyperparameters
        """
        self.state_size = state_size
        self.action_size = action_size
        
        # Hyperparameters
        self.learning_rate = config.get('learning_rate', 0.1)
        self.discount_factor = config.get('discount_factor', 0.95)
        self.epsilon = config.get('epsilon_start', 1.0)
        self.epsilon_min = config.get('epsilon_end', 0.01)
        self.epsilon_decay = config.get('epsilon_decay', 0.995)
        
        # Q-table (using dictionary for sparse representation)
        self.q_table = {}
    
    def _get_state_key(self, state):
        """Convert state to hashable key"""
        return tuple(state.astype(int))
    
    def _get_q_value(self, state, action):
        """Get Q-value for state-action pair"""
        state_key = self._get_state_key(state)
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        return self.q_table[state_key][action]
    
    def _set_q_value(self, state, action, value):
        """Set Q-value for state-action pair"""
        state_key = self._get_state_key(state)
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        self.q_table[state_key][action] = value
    
    def act(self, state, training=True):
        """
        Choose action using epsilon-greedy policy
        
        Args:
            state: Current state
            training: If True, use epsilon-greedy; if False, use greedy
            
        Returns:
            action: Selected action
        """
        if training and np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(self.action_size)
        else:
            # Exploit: best action
            state_key = self._get_state_key(state)
            if state_key not in self.q_table:
                return np.random.randint(self.action_size)
            return np.argmax(self.q_table[state_key])
    
    def learn(self, state, action, reward, next_state, done):
        """
        Update Q-value using Q-Learning update rule
        
        Q(s,a) = Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        # Current Q-value
        current_q = self._get_q_value(state, action)
        
        # Maximum Q-value for next state
        if done:
            max_next_q = 0
        else:
            next_state_key = self._get_state_key(next_state)
            if next_state_key not in self.q_table:
                max_next_q = 0
            else:
                max_next_q = np.max(self.q_table[next_state_key])
        
        # Q-Learning update
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        
        self._set_q_value(state, action, new_q)
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filepath):
        """Save Q-table to file"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'epsilon': self.epsilon
            }, f)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """Load Q-table from file"""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                self.q_table = data['q_table']
                self.epsilon = data.get('epsilon', self.epsilon_min)
            print(f"Model loaded from {filepath}")
        except FileNotFoundError:
            print(f"No model found at {filepath}")
