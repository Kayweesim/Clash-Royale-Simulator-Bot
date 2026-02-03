"""
Gymnasium Environment for Clash Royale Battle Simulator

Provides a reinforcement learning interface compatible with Stable-Baselines3, RLlib, etc.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import random

from .engine import BattleEngine
from .arena import Position
from .entities import Troop, Building


class ClashRoyaleGymEnv(gym.Env):
    """
    Gymnasium environment for Clash Royale battles.
    
    Observation Space: Box(3, 128, 128) - 3-channel image (channel-first) representing:
        - Channel 0: Owner mask (0=empty, 0.5=player 0, 1.0=player 1)
        - Channel 1: Troop type ID (normalized)
        - Channel 2: HP percentage (0-1)
    
    Action Space: Discrete(2304) - Encodes (card_idx, x_tile, y_tile):
        - 8 possible cards (hand size: 4 per player)
        - 18 x-tiles (arena width)
        - 16 y-tiles (player's deployable half of arena)
        - Total: 8 × 18 × 16 = 2304 actions
    
    Rewards: Based on crown differential, tower damage, and victory bonuses
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(
        self,
        data_file: str = "gamedata.json",
        speed_factor: float = 1.0,
        max_steps: int = 9090,  # ~5 minutes at 30 FPS
        obs_width: int = 128,
        obs_height: int = 128,
        render_mode: Optional[str] = None,
        fixed_deck: Optional[List[str]] = None,
        opponent_model = None,  # Optional: PPO model for opponent (self-play)
    ):
        super().__init__()
        
        self.data_file = data_file
        self.speed_factor = speed_factor
        self.max_steps = max_steps
        self.obs_width = obs_width
        self.obs_height = obs_height
        self.render_mode = render_mode
        self.fixed_deck = fixed_deck
        self.opponent_model = opponent_model
        
        # Environment state
        self.engine: Optional[BattleEngine] = None
        self.battle = None
        self.step_count = 0
        self.last_crowns = [0, 0]
        self.last_tower_hp = [[0, 0, 0], [0, 0, 0]]  # [king, left, right] for each player
        
        # Additional state tracking for reward shaping
        self.damage_dealt_history = []  # Track damage dealt in last 20 steps
        self.last_card_played = None  # Track last card played for positional rewards
        self.last_card_position = None  # Track position of last card played
        
        # Action space: 2304 discrete actions
        # card_idx (0-7) × x_tile (0-17) × y_tile (0-15)
        self.action_space = spaces.Discrete(2304)
        
        # Observation space: 3×128×128 image (channel-first for PyTorch/SB3)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3, obs_height, obs_width),  # Channel-first: (C, H, W)
            dtype=np.float32
        )
        
        # Card name mapping for visualization
        self.card_types = {}
        self._build_card_type_mapping()
    
    def _build_card_type_mapping(self) -> None:
        """Build a mapping from card names to integer IDs for observation encoding"""
        # Common Clash Royale cards (expandable)
        common_cards = [
            "Knight", "Archers", "Giant", "Minions", "Musketeer", "BabyDragon",
            "Balloon", "Wizard", "Prince", "MiniPEKKA", "Valkyrie", "HogRider",
            "FireSpirits", "IceSpirit", "Goblins", "Skeletons", "Bomber", "Cannon",
            "Tesla", "InfernoTower", "Arrows", "Fireball", "Zap", "Lightning",
            "Golem", "PEKKA", "LavaHound", "Miner", "Princess", "IceWizard",
            "Lumberjack", "SpearGoblins", "GoblinBarrel", "Graveyard", "Freeze",
            "Rage", "Mirror", "ElixirCollector", "Tornado", "Clone", "Poison",
            "DarkPrince", "Guards", "MegaMinion", "DartGoblin", "Bowler",
            "LumberJack", "IceBow", "ElectroWizard", "Tower", "KingTower"
        ]
        
        for idx, card in enumerate(common_cards, start=1):
            self.card_types[card] = idx / len(common_cards)  # Normalized 0-1
    
    def _get_card_type_value(self, card_name: str) -> float:
        """Get normalized type value for a card"""
        return self.card_types.get(card_name, 0.5)  # Default to 0.5 for unknown
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state"""
        super().reset(seed=seed)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # Create new battle
        self.engine = BattleEngine(self.data_file)
        self.battle = self.engine.create_battle()
        
        # Setup decks if specified
        if self.fixed_deck:
            for player in self.battle.players:
                player.deck = self.fixed_deck.copy()
                player.hand = self.fixed_deck[:4]
                player.cycle_queue.clear()
                for card in self.fixed_deck[4:]:
                    player.cycle_queue.append(card)
        
        self.step_count = 0
        self.last_crowns = [0, 0]
        self.last_tower_hp = [
            [self.battle.players[0].king_tower_hp, 
             self.battle.players[0].left_tower_hp, 
             self.battle.players[0].right_tower_hp],
            [self.battle.players[1].king_tower_hp,
             self.battle.players[1].left_tower_hp,
             self.battle.players[1].right_tower_hp]
        ]
        
        # Reset reward tracking
        self.damage_dealt_history = []
        self.last_card_played = None
        self.last_card_position = None
        
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one environment step.
        
        Args:
            action: Integer action encoding (card_idx, x, y)
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        if self.battle is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        
        # Decode action: action = card_idx * (18 * 16) + x_tile * 16 + y_tile
        card_idx = action // (18 * 16)
        remainder = action % (18 * 16)
        x_tile = remainder // 16
        y_tile = remainder % 16
        
        # Attempt to deploy card for player 0 (the RL agent)
        reward = 0.0
        deployment_success = self._try_deploy_card(0, card_idx, x_tile, y_tile)
        
        # Simulate opponent action (player 1) - simple heuristic or random
        self._opponent_action()
        
        # Step the battle simulation multiple times for smoother gameplay
        steps_per_action = 10  # Each RL action = 10 game ticks (~0.33 seconds)
        for _ in range(steps_per_action):
            if not self.battle.game_over:
                self.battle.step(self.speed_factor)
        
        self.step_count += steps_per_action
        
        # Calculate reward
        reward = self._calculate_reward(deployment_success)
        
        # Check termination conditions
        terminated = self.battle.game_over
        truncated = self.step_count >= self.max_steps
        
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, reward, terminated, truncated, info
    
    def _try_deploy_card(self, player_id: int, card_idx: int, x_tile: int, y_tile: int) -> bool:
        """
        Attempt to deploy a card for the given player.
        
        Returns:
            True if deployment was successful, False otherwise
        """
        player = self.battle.players[player_id]
        
        # Check if card index is valid
        if card_idx >= len(player.hand):
            return False
        
        card_name = player.hand[card_idx]
        
        # Convert tile coordinates to position
        # Player 0 deploys in bottom half (y: 0-15)
        # Player 1 deploys in top half (y: 16-31)
        if player_id == 0:
            y_pos = y_tile + 0.5  # Bottom half: 0.5 to 15.5
        else:
            y_pos = y_tile + 16 + 0.5  # Top half: 16.5 to 31.5
        
        x_pos = x_tile + 0.5  # 0.5 to 17.5
        position = Position(x_pos, y_pos)
        
        # Track card played for reward calculation (only for player 0)
        if player_id == 0:
            self.last_card_played = card_name
            self.last_card_position = position
        
        # Try to deploy the card
        return self.battle.deploy_card(player_id, card_name, position)
    
    def _opponent_action(self) -> None:
        """
        Opponent AI - uses RL model if provided, otherwise random.
        
        For self-play: opponent_model should be a trained PPO model
        For random play: opponent_model = None
        """
        player = self.battle.players[1]
        
        # Self-play mode: Use opponent model
        if self.opponent_model is not None:
            # Get observation from opponent's perspective (flip arena)
            obs = self._get_observation_for_player(1)
            
            # Get action from opponent model
            action, _ = self.opponent_model.predict(obs, deterministic=False)
            
            # Decode and execute action
            card_idx = action // (18 * 16)
            remainder = action % (18 * 16)
            x_tile = remainder // 16
            y_tile = remainder % 16
            
            self._try_deploy_card(1, card_idx, x_tile, y_tile)
        
        # Random mode: Simple random deployment
        else:
            # Only act 10% of the time to avoid spam
            if random.random() > 0.1:
                return
            
            # Try to play a random card if we have enough elixir
            if player.elixir >= 3.0 and player.hand:
                card_idx = random.randint(0, len(player.hand) - 1)
                x_tile = random.randint(0, 17)
                y_tile = random.randint(0, 15)  # Opponent deploys in their half (16-31)
                
                self._try_deploy_card(1, card_idx, x_tile, y_tile)
    
    def _calculate_reward(self, deployment_success: bool) -> float:
        """
        Calculate reward based on battle state changes.
        
        Rewards:
            - Crown differential: +20 per crown gained over opponent
            - Tower damage: +0.02 per HP damage to opponent, -0.022 per HP damage taken
            - Positional deployment: Rewards for strategic card placement
            - Spell value: Rewards for effective spell usage on troops
            - Elixir trade efficiency: Bonus for positive elixir trades
            - Survival reward: Incentive for staying alive while dealing damage
            - Elixir management: -0.5 per step if at max elixir (10)
            - Invalid action penalty: -2.0 for failed deployment
            - Victory: +100 for win, -100 for loss
        
        Returns:
            Calculated reward value
        """
        reward = 0.0
        
        # 1. Fetch Current State
        current_crowns = [p.get_crown_count() for p in self.battle.players]
        player = self.battle.players[0]
        opponent = self.battle.players[1]
        
        # current_tower_hp order: [King, Left, Right]
        current_tower_hp = [
            [player.king_tower_hp, player.left_tower_hp, player.right_tower_hp],
            [opponent.king_tower_hp, opponent.left_tower_hp, opponent.right_tower_hp]
        ]

        # 2. Crown Differential (Scale: 10.0 - 20.0)
        crown_diff = (current_crowns[0] - self.last_crowns[0]) - (current_crowns[1] - self.last_crowns[1])
        reward += crown_diff * 20.0

        # 3. Tower Damage Rewards (Weighted)
        total_damage_dealt = 0
        for i in range(3):
            # Weight King Tower damage (index 0) more than Princess Towers (1, 2)
            weight = 0.02 if i == 0 else 0.01
            
            # Damage dealt to opponent (Positive)
            dealt = max(0, self.last_tower_hp[1][i] - current_tower_hp[1][i])
            reward += dealt * weight
            total_damage_dealt += dealt
            
            # Damage taken (Negative)
            taken = max(0, self.last_tower_hp[0][i] - current_tower_hp[0][i])
            reward -= taken * weight * 1.1
        
        # Track damage dealt for survival reward
        self.damage_dealt_history.append(total_damage_dealt)
        if len(self.damage_dealt_history) > 20:
            self.damage_dealt_history.pop(0)

        # 4. POSITIONAL DEPLOYMENT REWARDS
        if deployment_success and self.last_card_played and self.last_card_position:
            card_name = self.last_card_played
            pos = self.last_card_position
            
            # HogRider positioning: reward bridge placement, penalize back placement
            if card_name == "HogRider":
                # River is at y=15-16, bridge is within 3 tiles (y: 12-19)
                if 12.0 <= pos.y <= 19.0:
                    reward += 5.0  # Good placement near bridge
                elif pos.y < 8.0:  # Back half of own side (near king tower at y=2.5)
                    reward -= 5.0  # Penalty for defensive hog placement
            
            # Cannon positioning: reward kill zone placement
            if card_name == "Cannon":
                # Kill zone: X between 7.0 and 11.0, Y in middle of our side (6-12)
                if 7.0 <= pos.x <= 11.0 and 6.0 <= pos.y <= 12.0:
                    reward += 2.0  # Good defensive placement
        
        # 5. SPELL VALUE DETECTION
        if deployment_success and self.last_card_played in ["Fireball", "Log"]:
            # Calculate damage to enemy troops (not towers)
            troop_damage = 0
            pos = self.last_card_position
            
            if pos:
                # Define spell radius (Fireball: 2.5 tiles, Log: wider area)
                spell_radius = 2.5 if self.last_card_played == "Fireball" else 4.0
                
                # Count enemy troops hit by spell
                for entity in self.battle.entities.values():
                    if entity.player_id == 1 and entity.is_alive:  # Enemy unit
                        # Check if it's a troop (not building/tower)
                        if isinstance(entity, Troop):
                            # Calculate distance from spell center
                            dx = entity.position.x - pos.x
                            dy = entity.position.y - pos.y
                            distance = (dx**2 + dy**2) ** 0.5
                            
                            if distance <= spell_radius:
                                # Estimate damage based on spell and unit HP
                                troop_damage += min(entity.hitpoints, 500)  # Fireball deals ~500 dmg
                
                # Reward for hitting troops with spells
                if troop_damage > 0:
                    reward += troop_damage * 0.05
        
        # 6. ELIXIR TRADE EFFICIENCY
        # Track units killed and calculate elixir trades
        # (This is a simplified version - could be enhanced with more tracking)
        for entity in self.battle.entities.values():
            if not entity.is_alive and entity.player_id == 1:  # Enemy unit just died
                # Check if it died recently (within this step)
                if hasattr(entity, 'card_stats') and entity.card_stats:
                    enemy_cost = getattr(entity.card_stats, 'mana_cost', 0)
                    # Simplified: assume agent spent less than enemy if killing their units
                    # More sophisticated tracking would compare actual elixir spent
                    if enemy_cost > 3:  # If killed a unit worth more than 3 elixir
                        reward += 1.0  # Positive trade bonus

        # 7. IDLE/STALLING PREVENTION - SURVIVAL REWARD
        # Give small survival reward if dealing damage consistently
        recent_damage = sum(self.damage_dealt_history) if self.damage_dealt_history else 0
        if recent_damage > 0:  # Has dealt damage in last 20 steps
            reward += 0.1  # Small survival reward for active play
        
        # 8. Elixir Management (Crucial for pacing)
        if player.elixir >= 10.0:
            reward -= 0.5  # Per-step penalty for inactivity
        
        # 9. Invalid Action Penalty
        if not deployment_success:
            reward -= 2.0

        # 10. Victory/Defeat (Scale: 100.0)
        if self.battle.game_over:
            if self.battle.winner == 0:
                reward += 100.0
            elif self.battle.winner == 1:
                reward -= 100.0

        # Update state for next step
        self.last_crowns = current_crowns
        self.last_tower_hp = current_tower_hp
        
        return reward
    
    def _get_observation_for_player(self, player_id: int) -> np.ndarray:
        """
        Generate observation from a specific player's perspective.
        For player 1, flip the arena vertically so they see from top-down.
        
        Args:
            player_id: 0 or 1
            
        Returns:
            3×128×128 numpy array (channel-first)
        """
        obs = np.zeros((3, self.obs_height, self.obs_width), dtype=np.float32)
        
        if self.battle is None:
            return obs
        
        # Scale factor: arena is 18x32 tiles, observation is 128x128
        x_scale = self.obs_width / 18.0
        y_scale = self.obs_height / 32.0
        
        # Render entities onto observation grid
        for entity in self.battle.entities.values():
            if not entity.is_alive:
                continue
            
            # Skip entities with invalid card_stats
            if not hasattr(entity, 'card_stats') or entity.card_stats is None:
                continue
            
            # Convert position to observation coordinates
            obs_x = int(entity.position.x * x_scale)
            obs_y = int(entity.position.y * y_scale)
            
            # Clamp to valid range
            obs_x = np.clip(obs_x, 0, self.obs_width - 1)
            obs_y = np.clip(obs_y, 0, self.obs_height - 1)
            
            # Channel 0: Owner (0.5 for player 0, 1.0 for player 1)
            obs[0, obs_y, obs_x] = 0.5 if entity.player_id == 0 else 1.0
            
            # Channel 1: Card type (normalized)
            card_name = getattr(entity.card_stats, 'name', 'Unknown')
            card_type_value = self._get_card_type_value(card_name)
            obs[1, obs_y, obs_x] = card_type_value
            
            # Channel 2: HP percentage
            hp_percent = entity.hitpoints / entity.max_hitpoints if entity.max_hitpoints > 0 else 0
            obs[2, obs_y, obs_x] = hp_percent
        
        # For player 1, flip the observation vertically (they see from opposite side)
        if player_id == 1:
            obs = np.flip(obs, axis=1).copy()  # Flip height dimension
            
            # Also swap owner values (their units are 0.5, opponent is 1.0)
            owner_channel = obs[0]
            obs[0] = np.where(owner_channel == 0.5, 1.0, 
                             np.where(owner_channel == 1.0, 0.5, 0.0))
        
        return obs
    
    def _get_observation(self) -> np.ndarray:
        """
        Generate observation tensor from current battle state (player 0 perspective).
        
        Returns:
            3×128×128 numpy array (channel-first) with:
            - Channel 0: Owner mask (0=empty, 0.5=player 0, 1.0=player 1)
            - Channel 1: Troop type (normalized card ID)
            - Channel 2: HP percentage
        """
        return self._get_observation_for_player(0)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about current state"""
        if self.battle is None:
            return {}
        
        # Get crown counts
        player_0_crowns = self.battle.players[0].get_crown_count()
        player_1_crowns = self.battle.players[1].get_crown_count()
        
        # Determine winner - if game_over is False but we're at max_steps,
        # use crown count to determine winner (for truncated episodes)
        winner = self.battle.winner
        if not self.battle.game_over and self.step_count >= self.max_steps:
            # Episode truncated - determine winner by crown count
            if player_0_crowns > player_1_crowns:
                winner = 0
            elif player_1_crowns > player_0_crowns:
                winner = 1
            # else: winner stays None (draw)
        
        return {
            "time": self.battle.time,
            "tick": self.battle.tick,
            "step_count": self.step_count,
            "player_0_elixir": self.battle.players[0].elixir,
            "player_1_elixir": self.battle.players[1].elixir,
            "player_0_crowns": player_0_crowns,
            "player_1_crowns": player_1_crowns,
            "player_0_hand": self.battle.players[0].hand.copy(),
            "player_1_hand": self.battle.players[1].hand.copy(),
            "game_over": self.battle.game_over,
            "winner": winner,
            "double_elixir": self.battle.double_elixir,
            "triple_elixir": self.battle.triple_elixir,
            "overtime": self.battle.overtime,
        }
    
    def render(self):
        """Render the environment (optional - requires pygame)"""
        if self.render_mode == "human":
            # Could integrate with visualize_battle.py here
            pass
        elif self.render_mode == "rgb_array":
            # Return RGB array representation
            return (self._get_observation() * 255).astype(np.uint8)
    
    def close(self):
        """Clean up resources"""
        self.engine = None
        self.battle = None


# Convenience function for quick testing
def make_clash_env(**kwargs) -> ClashRoyaleGymEnv:
    """
    Create a ClashRoyaleGymEnv with default or custom parameters.
    
    Example:
        env = make_clash_env(speed_factor=10.0, max_steps=5000)
    """
    return ClashRoyaleGymEnv(**kwargs)
