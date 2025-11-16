import pygame
import sys
import os
from game_environment import TomJerryEnv
from agent import QLearningAgent
import numpy as np
import yaml

class GameUI:
    def __init__(self, width=800, height=600):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Tom & Jerry RL Game")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 48)
        self.small_font = pygame.font.Font(None, 28)
        self.tiny_font = pygame.font.Font(None, 20)
        
        # Colors
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.RED = (255, 0, 0)
        self.BLUE = (0, 0, 255)
        self.GREEN = (0, 255, 0)
        self.GRAY = (200, 200, 200)
        self.DARK_GRAY = (100, 100, 100)
        self.YELLOW = (255, 255, 0)
        
    def draw_menu(self):
        """Draw the main menu"""
        self.screen.fill(self.WHITE)
        
        # Title
        title = self.font.render("Tom & Jerry RL", True, self.BLUE)
        self.screen.blit(title, (self.width//2 - title.get_width()//2, 80))
        
        # Subtitle
        subtitle = self.tiny_font.render("Reinforcement Learning Project", True, self.DARK_GRAY)
        self.screen.blit(subtitle, (self.width//2 - subtitle.get_width()//2, 140))
        
        # Menu options
        options = [
            "1. Train New Agent",
            "2. Watch Trained Agent",
            "3. Play Manually",
            "4. View Statistics",
            "5. Exit"
        ]
        
        for i, option in enumerate(options):
            text = self.small_font.render(option, True, self.BLACK)
            y_pos = 220 + i * 60
            
            # Draw button background
            button_rect = pygame.Rect(self.width//2 - 200, y_pos - 10, 400, 50)
            pygame.draw.rect(self.screen, self.GRAY, button_rect, border_radius=10)
            pygame.draw.rect(self.screen, self.BLACK, button_rect, 2, border_radius=10)
            
            # Draw text
            self.screen.blit(text, (self.width//2 - text.get_width()//2, y_pos))
        
        # Instructions
        instruction = self.tiny_font.render("Press the number key to select an option", True, self.DARK_GRAY)
        self.screen.blit(instruction, (self.width//2 - instruction.get_width()//2, 550))
        
        pygame.display.flip()
    
    def draw_game(self, env, episode=0, total_reward=0, steps=0, epsilon=0):
        """Draw the game environment"""
        self.screen.fill(self.WHITE)
        
        # Calculate cell size
        grid_size = env.grid_size
        cell_size = min((self.width - 200) // grid_size, (self.height - 100) // grid_size)
        offset_x = 100
        offset_y = 50
        
        # Draw grid
        for i in range(grid_size):
            for j in range(grid_size):
                rect = pygame.Rect(offset_x + j * cell_size, offset_y + i * cell_size, 
                                 cell_size, cell_size)
                pygame.draw.rect(self.screen, self.GRAY, rect, 1)
        
        # Draw obstacles
        for obs in env.obstacles:
            rect = pygame.Rect(offset_x + obs[1] * cell_size, offset_y + obs[0] * cell_size,
                             cell_size, cell_size)
            pygame.draw.rect(self.screen, self.DARK_GRAY, rect)
        
        # Draw Jerry (target)
        jerry_rect = pygame.Rect(offset_x + env.jerry_pos[1] * cell_size + cell_size//4,
                                offset_y + env.jerry_pos[0] * cell_size + cell_size//4,
                                cell_size//2, cell_size//2)
        pygame.draw.circle(self.screen, self.YELLOW, jerry_rect.center, cell_size//3)
        jerry_text = self.tiny_font.render("J", True, self.BLACK)
        self.screen.blit(jerry_text, (jerry_rect.centerx - jerry_text.get_width()//2,
                                     jerry_rect.centery - jerry_text.get_height()//2))
        
        # Draw Tom (agent)
        tom_rect = pygame.Rect(offset_x + env.tom_pos[1] * cell_size + cell_size//4,
                              offset_y + env.tom_pos[0] * cell_size + cell_size//4,
                              cell_size//2, cell_size//2)
        pygame.draw.circle(self.screen, self.RED, tom_rect.center, cell_size//3)
        tom_text = self.tiny_font.render("T", True, self.WHITE)
        self.screen.blit(tom_text, (tom_rect.centerx - tom_text.get_width()//2,
                                   tom_rect.centery - tom_text.get_height()//2))
        
        # Draw statistics panel
        stats_x = offset_x + grid_size * cell_size + 20
        stats_y = offset_y
        
        stats = [
            f"Episode: {episode}",
            f"Steps: {steps}",
            f"Reward: {total_reward:.1f}",
            f"Epsilon: {epsilon:.3f}"
        ]
        
        for i, stat in enumerate(stats):
            text = self.small_font.render(stat, True, self.BLACK)
            self.screen.blit(text, (stats_x, stats_y + i * 40))
        
        # Draw controls
        controls_y = stats_y + 200
        control_text = self.tiny_font.render("Controls:", True, self.BLACK)
        self.screen.blit(control_text, (stats_x, controls_y))
        
        controls = [
            "Arrow Keys: Move",
            "Space: Pause",
            "ESC: Menu",
            "R: Reset"
        ]
        
        for i, control in enumerate(controls):
            text = self.tiny_font.render(control, True, self.DARK_GRAY)
            self.screen.blit(text, (stats_x, controls_y + 30 + i * 25))
        
        pygame.display.flip()
    
    def get_menu_choice(self):
        """Wait for menu selection"""
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return 5
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_1:
                        return 1
                    elif event.key == pygame.K_2:
                        return 2
                    elif event.key == pygame.K_3:
                        return 3
                    elif event.key == pygame.K_4:
                        return 4
                    elif event.key == pygame.K_5:
                        return 5
            
            self.clock.tick(30)
    
    def show_message(self, message, duration=2000):
        """Show a message on screen"""
        overlay = pygame.Surface((self.width, self.height))
        overlay.set_alpha(200)
        overlay.fill(self.BLACK)
        self.screen.blit(overlay, (0, 0))
        
        text = self.font.render(message, True, self.WHITE)
        self.screen.blit(text, (self.width//2 - text.get_width()//2, 
                               self.height//2 - text.get_height()//2))
        
        pygame.display.flip()
        pygame.time.wait(duration)


def train_agent(ui, config):
    """Training mode"""
    from train import train
    ui.show_message("Starting Training...", 1000)
    train(config, ui)


def watch_agent(ui, config):
    """Watch trained agent mode"""
    env = TomJerryEnv(config['environment']['grid_size'])
    agent = QLearningAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n,
        config=config['agent']
    )
    
    # Load trained model
    model_path = 'saved_models/best_model.npy'
    if os.path.exists(model_path):
        agent.load(model_path)
        ui.show_message("Model Loaded!", 1000)
    else:
        ui.show_message("No trained model found! Train first.", 2000)
        return
    
    running = True
    episode = 0
    
    while running:
        state = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done and running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
            
            action = agent.act(state, training=False)
            next_state, reward, done, _ = env.step(action)
            
            total_reward += reward
            steps += 1
            state = next_state
            
            ui.draw_game(env, episode, total_reward, steps, agent.epsilon)
            ui.clock.tick(5)  # Slow down for visualization
        
        episode += 1
        if done and reward > 0:
            ui.show_message("Tom Caught Jerry!", 1000)


def play_manually(ui, config):
    """Manual play mode"""
    env = TomJerryEnv(config['environment']['grid_size'])
    state = env.reset()
    total_reward = 0
    steps = 0
    done = False
    running = True
    
    ui.show_message("Use Arrow Keys to Move Tom!", 2000)
    
    while running and not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                action = None
                if event.key == pygame.K_UP:
                    action = 0
                elif event.key == pygame.K_DOWN:
                    action = 1
                elif event.key == pygame.K_LEFT:
                    action = 2
                elif event.key == pygame.K_RIGHT:
                    action = 3
                elif event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    state = env.reset()
                    total_reward = 0
                    steps = 0
                    done = False
                
                if action is not None:
                    next_state, reward, done, _ = env.step(action)
                    total_reward += reward
                    steps += 1
                    state = next_state
        
        ui.draw_game(env, 0, total_reward, steps, 0)
        ui.clock.tick(30)
        
        if done:
            if reward > 0:
                ui.show_message(f"You Won in {steps} steps!", 2000)
            else:
                ui.show_message("Game Over!", 2000)
            running = False


def main():
    # Load configuration
    config_path = 'configs/config.yaml'
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Default configuration
        config = {
            'environment': {
                'grid_size': 10,
                'max_steps': 100
            },
            'agent': {
                'learning_rate': 0.1,
                'discount_factor': 0.95,
                'epsilon_start': 1.0,
                'epsilon_end': 0.01,
                'epsilon_decay': 0.995
            },
            'training': {
                'episodes': 1000,
                'save_frequency': 100
            }
        }
    
    # Create necessary directories
    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('configs', exist_ok=True)
    os.makedirs('docs', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    
    ui = GameUI()
    
    running = True
    while running:
        ui.draw_menu()
        choice = ui.get_menu_choice()
        
        if choice == 1:
            train_agent(ui, config)
        elif choice == 2:
            watch_agent(ui, config)
        elif choice == 3:
            play_manually(ui, config)
        elif choice == 4:
            ui.show_message("Statistics View - Coming Soon!", 2000)
        elif choice == 5:
            running = False
    
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
