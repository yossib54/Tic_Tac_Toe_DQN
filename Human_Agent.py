from TicTacToe import TicTacToe
import pygame
from Graphics import *

class Human_Agent:
    """
    An agent that allows a human player to interact with the game.
    Captures mouse clicks on the Pygame interface and translates them into moves.
    """
    def __init__(self, player, env: TicTacToe, graphics: Graphics):
        self.env = env
        self.player = player
        self.graphics = graphics

    def get_action(self, events):
        """
        Polls pygame events to check for mouse button clicks.
        Maps the mouse click coordinates to a board cell and validates the move.
        
        Args:
            events (list): List of pygame events polled during the current frame.
        Returns:
            tuple: (row, col) action if a legal cell was clicked, None otherwise.
        """
        for event in events:
            if event.type == pygame.MOUSEBUTTONDOWN:
                pos = pygame.mouse.get_pos()
                action = self.graphics.calc_row_col(pos)
                # Ensure the click maps to a valid board position and the spot is empty
                if action and self.env.legal(self.env.state, action):
                    return action
        return None

    def __call__(self, events=None, state=None, env=None, train=None):
        """Allows calling the agent instance as a function."""
        return self.get_action(events)
    

