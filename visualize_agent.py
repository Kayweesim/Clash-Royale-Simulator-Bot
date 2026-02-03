#!/usr/bin/env python3
"""
Visualize RL Agent Playing Clash Royale in Real-Time

Watch your trained agent (or random agent) play battles with pygame visualization.
"""

import pygame
import sys
import argparse
sys.path.append('src')

from src.clasher.gym_env import ClashRoyaleGymEnv
from src.clasher.arena import Position
from stable_baselines3 import PPO
import numpy as np  

# Initialize Pygame
pygame.init()

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (255, 100, 100)
BLUE = (100, 100, 255)
GREEN = (100, 255, 100)
GRAY = (128, 128, 128)
DARK_GRAY = (64, 64, 64)
YELLOW = (255, 255, 100)
PURPLE = (255, 100, 255)
CYAN = (100, 255, 255)
ORANGE = (255, 165, 0)

# Screen settings
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 900
TILE_SIZE = 22
ARENA_WIDTH = 18 * TILE_SIZE
ARENA_HEIGHT = 32 * TILE_SIZE
ARENA_X = 50
ARENA_Y = 50


class AgentVisualizer:
    def __init__(self, model_path=None, use_selfplay=False, opponent_model_path=None, speed_factor=1.0):
        """
        Args:
            model_path: Path to trained PPO model (None for random agent)
            use_selfplay: If True, opponent also uses the model
            opponent_model_path: Path to opponent model (for self-play with different versions)
            speed_factor: Simulation speed multiplier
        """
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Clash Royale RL Agent Visualization")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)
        self.large_font = pygame.font.Font(None, 32)
        
        # Load agent model
        self.agent_model = None
        if model_path:
            print(f"Loading agent model from {model_path}...")
            self.agent_model = PPO.load(model_path)
            print("✓ Agent model loaded")
        else:
            print("No model provided - using random agent")
        
        # Load opponent model
        self.opponent_model = None
        if use_selfplay:
            if opponent_model_path:
                print(f"Loading opponent model from {opponent_model_path}...")
                self.opponent_model = PPO.load(opponent_model_path)
                print("✓ Opponent model loaded (different version)")
            elif self.agent_model:
                print("Using same model for opponent (self-play)")
                self.opponent_model = self.agent_model
            else:
                print("Self-play requested but no models available - using random opponent")
        
        # Create environment
        self.env = ClashRoyaleGymEnv(
            speed_factor=speed_factor,
            max_steps=9090,  # Full ~5 minutes (300s / 0.033s per tick / 10 ticks per action)
            opponent_model=self.opponent_model,
            fixed_deck=[
                # Hog 2.6 Deck (same as training)
                "Cannon", "Fireball", "HogRider", "IceGolem", "IceSpirit", "Musketeer", "Skeletons", "Log"
            ]
        )
        
        # Visualization settings
        self.tile_size = TILE_SIZE
        self.running = True
        self.paused = False
        
        # Stats
        self.episode_count = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        
        print("\n🎮 Controls:")
        print("  SPACE - Pause/Resume")
        print("  R - Reset episode")
        print("  ESC - Quit")
        print("  +/- - Adjust speed")
    
    def run(self):
        """Main visualization loop"""
        obs, info = self.env.reset()
        
        while self.running:
            self.handle_events()
            
            if not self.paused:
                # Get action from agent or random
                if self.agent_model:
                    action, _ = self.agent_model.predict(obs, deterministic=False)
                else:
                    action = self.env.action_space.sample()
                
                # Step environment
                try:
                    obs, reward, terminated, truncated, info = self.env.step(action)
                except RuntimeError as e:
                    # Simulator has dictionary iteration bug - reset and continue
                    if "dictionary changed size during iteration" in str(e):
                        print(f"⚠️  Simulator bug encountered - resetting episode")
                        obs, info = self.env.reset()
                        continue
                    else:
                        raise
                
                # Check if episode ended
                if terminated or truncated:
                    self.episode_count += 1
                    if info.get('winner') == 0:
                        self.wins += 1
                    elif info.get('winner') == 1:
                        self.losses += 1
                    else:
                        self.draws += 1
                    
                    print(f"\n📊 Episode {self.episode_count} ended!")
                    print(f"   Result: {'WIN' if info.get('winner') == 0 else 'LOSS' if info.get('winner') == 1 else 'DRAW'}")
                    print(f"   Crowns: {info.get('player_0_crowns', 0)}-{info.get('player_1_crowns', 0)}")
                    print(f"   Record: {self.wins}W-{self.losses}L-{self.draws}D")
                    
                    # Auto-reset
                    obs, info = self.env.reset()
            
            # Render
            self.render(info)
            self.clock.tick(30)  # 30 FPS, independent of simulation speed
        
        pygame.quit()
    
    def handle_events(self):
        """Handle keyboard/mouse events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_r:
                    self.env.reset()
                elif event.key == pygame.K_EQUALS or event.key == pygame.K_PLUS:
                    self.env.speed_factor = min(10.0, self.env.speed_factor + 0.5)
                    print(f"Speed: {self.env.speed_factor}x")
                elif event.key == pygame.K_MINUS:
                    self.env.speed_factor = max(0.5, self.env.speed_factor - 0.5)
                    print(f"Speed: {self.env.speed_factor}x")
    
    def render(self, info):
        """Render the battle state"""
        self.screen.fill(BLACK)
        
        # Draw arena
        self.draw_arena()
        
        # Draw entities
        self.draw_entities()
        
        # Draw UI
        self.draw_ui(info)
        
        pygame.display.flip()
    
    def draw_arena(self):
        """Draw the arena grid and features"""
        # Arena background
        arena_rect = pygame.Rect(ARENA_X, ARENA_Y, ARENA_WIDTH, ARENA_HEIGHT)
        pygame.draw.rect(self.screen, DARK_GRAY, arena_rect)
        
        # Grid lines
        for x in range(19):
            pygame.draw.line(self.screen, GRAY,
                           (ARENA_X + x * self.tile_size, ARENA_Y),
                           (ARENA_X + x * self.tile_size, ARENA_Y + ARENA_HEIGHT))
        for y in range(33):
            pygame.draw.line(self.screen, GRAY,
                           (ARENA_X, ARENA_Y + y * self.tile_size),
                           (ARENA_X + ARENA_WIDTH, ARENA_Y + y * self.tile_size))
        
        # River (y=15-16)
        river_y = ARENA_Y + 15 * self.tile_size
        river_rect = pygame.Rect(ARENA_X, river_y, ARENA_WIDTH, 2 * self.tile_size)
        pygame.draw.rect(self.screen, CYAN, river_rect, 0)
        
        # Bridges
        bridge_width = 3 * self.tile_size
        left_bridge = pygame.Rect(ARENA_X + 2 * self.tile_size, river_y, bridge_width, 2 * self.tile_size)
        right_bridge = pygame.Rect(ARENA_X + 13 * self.tile_size, river_y, bridge_width, 2 * self.tile_size)
        pygame.draw.rect(self.screen, GRAY, left_bridge)
        pygame.draw.rect(self.screen, GRAY, right_bridge)
        
        # Center line
        center_y = ARENA_Y + 16 * self.tile_size
        pygame.draw.line(self.screen, YELLOW, (ARENA_X, center_y), (ARENA_X + ARENA_WIDTH, center_y), 2)
    
    def draw_entities(self):
        """Draw all entities (units, buildings, towers)"""
        if self.env.battle is None:
            return
        
        for entity in self.env.battle.entities.values():
            if not entity.is_alive:
                continue
            
            # Convert position to screen coordinates
            # Flip Y so player 0 (agent) appears at BOTTOM of screen (like real Clash Royale)
            screen_x = ARENA_X + int(entity.position.x * self.tile_size)
            screen_y = ARENA_Y + int((32.0 - entity.position.y) * self.tile_size)  # Flip Y axis
            
            # Determine color based on player
            color = BLUE if entity.player_id == 0 else RED
            
            # Draw entity circle
            collision_radius = getattr(entity.card_stats, 'collision_radius', None) if entity.card_stats else None
            collision_radius = collision_radius if collision_radius is not None else 0.5
            radius = max(3, int(collision_radius * self.tile_size))
            pygame.draw.circle(self.screen, color, (screen_x, screen_y), radius)
            
            # Draw health bar
            hp_percent = entity.hitpoints / entity.max_hitpoints if entity.max_hitpoints > 0 else 0
            bar_width = radius * 2
            bar_height = 3
            bar_x = screen_x - radius
            bar_y = screen_y - radius - 5
            
            # Background (red)
            pygame.draw.rect(self.screen, RED, (bar_x, bar_y, bar_width, bar_height))
            # Health (green)
            pygame.draw.rect(self.screen, GREEN, (bar_x, bar_y, int(bar_width * hp_percent), bar_height))
            
            # Draw name (small)
            if hasattr(entity, 'card_stats') and entity.card_stats:
                name = getattr(entity.card_stats, 'name', 'Unknown')
                name_text = self.small_font.render(name[:8], True, WHITE)
                self.screen.blit(name_text, (screen_x - name_text.get_width() // 2, screen_y + radius + 2))
    
    def draw_ui(self, info):
        """Draw UI elements (elixir, crowns, stats)"""
        ui_x = ARENA_X + ARENA_WIDTH + 30
        ui_y = ARENA_Y
        
        # Title
        title = self.large_font.render("RL Agent Battle", True, WHITE)
        self.screen.blit(title, (ui_x, ui_y))
        ui_y += 50
        
        # Agent info
        agent_text = "Agent: " + ("Trained Model" if self.agent_model else "Random")
        text = self.font.render(agent_text, True, GREEN)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 30
        
        opponent_text = "Opponent: " + ("Self-Play" if self.opponent_model else "Random")
        text = self.font.render(opponent_text, True, ORANGE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 50
        
        # Player 0 (Agent) stats
        text = self.font.render("PLAYER 0 (Agent)", True, BLUE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 25
        
        elixir_0 = info.get('player_0_elixir', 0)
        text = self.font.render(f"Elixir: {elixir_0:.1f}", True, WHITE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 25
        
        crowns_0 = info.get('player_0_crowns', 0)
        text = self.font.render(f"Crowns: {crowns_0}", True, WHITE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 25
        
        hand_0 = info.get('player_0_hand', [])
        text = self.small_font.render(f"Hand: {', '.join(hand_0[:2])}", True, WHITE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 50
        
        # Player 1 (Opponent) stats
        text = self.font.render("PLAYER 1 (Opponent)", True, RED)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 25
        
        elixir_1 = info.get('player_1_elixir', 0)
        text = self.font.render(f"Elixir: {elixir_1:.1f}", True, WHITE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 25
        
        crowns_1 = info.get('player_1_crowns', 0)
        text = self.font.render(f"Crowns: {crowns_1}", True, WHITE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 50
        
        # Game info
        time = info.get('time', 0)
        text = self.font.render(f"Time: {time:.1f}s", True, WHITE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 25
        
        if info.get('double_elixir', False):
            text = self.font.render("DOUBLE ELIXIR", True, PURPLE)
            self.screen.blit(text, (ui_x, ui_y))
            ui_y += 25
        
        if info.get('overtime', False):
            text = self.font.render("OVERTIME", True, YELLOW)
            self.screen.blit(text, (ui_x, ui_y))
            ui_y += 25
        
        # Episode stats
        ui_y += 30
        text = self.font.render(f"Episodes: {self.episode_count}", True, WHITE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 25
        
        text = self.font.render(f"Record: {self.wins}W-{self.losses}L-{self.draws}D", True, WHITE)
        self.screen.blit(text, (ui_x, ui_y))
        ui_y += 25
        
        if self.wins + self.losses > 0:
            win_rate = self.wins / (self.wins + self.losses) * 100
            text = self.font.render(f"Win Rate: {win_rate:.1f}%", True, GREEN)
            self.screen.blit(text, (ui_x, ui_y))
        
        # Pause indicator
        if self.paused:
            pause_text = self.large_font.render("PAUSED", True, YELLOW)
            x = SCREEN_WIDTH // 2 - pause_text.get_width() // 2
            y = SCREEN_HEIGHT - 60
            self.screen.blit(pause_text, (x, y))


def main():
    parser = argparse.ArgumentParser(description="Visualize RL agent playing Clash Royale")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained model (e.g., ./models/clash_ppo/final_model.zip)")
    parser.add_argument("--selfplay", action="store_true",
                        help="Enable self-play (opponent uses same model)")
    parser.add_argument("--opponent-model", type=str, default=None,
                        help="Path to opponent model (for self-play with different versions)")
    parser.add_argument("--speed", type=float, default=0.5,
                        help="Simulation speed multiplier (default: 0.5)")
    
    args = parser.parse_args()
    
    visualizer = AgentVisualizer(
        model_path=args.model,
        use_selfplay=args.selfplay,
        opponent_model_path=args.opponent_model,
        speed_factor=args.speed
    )
    
    visualizer.run()


if __name__ == "__main__":
    main()
