from TicTacToe import TicTacToe
import pygame
import numpy as np
from Graphics import *
import random

class Random_Agent:
    """
    An agent that plays Tic-Tac-Toe by making completely random legal moves.
    """
    def __init__(self, player, env: TicTacToe, graphics: Graphics = None):
        self.env = env
        self.player = player
        self.graphics = graphics

    def get_action(self, events=None, state = None, epoch=None, train = None):
        """
        Randomly chooses a legal action coordinates (row, col) from the board.
        
        Args:
            state (State): Current board state. Defaults to environment state if None.
        Returns:
            tuple: (row, col) coordinates of the chosen move.
        """
        if state is None:
            state = self.env.state
        board = state.board
        
        # Locate empty cells (containing 0)
        indices = np.where(board == 0)
        actions = list(zip(indices[0], indices[1]))
        
        # Randomly choose one of the legal actions
        action = random.choice(actions)
        return action

    def get_state_action (self, state, epoch = None):
        """
        Gets the action and performs a simulated step to get the next state and reward.
        
        Args:
            state (State): Current state.
        Returns:
            tuple: (action, reward, next_state)
        """
        action = self.get_action(state=state)
        next_state, reward = self.env.next_state(state, action)
        return action, reward, next_state


    def __call__(self, events=None, state=None):
        """Allows calling the agent object as a function (interface compatibility)."""
        return self.get_action(events=events, state = state)
