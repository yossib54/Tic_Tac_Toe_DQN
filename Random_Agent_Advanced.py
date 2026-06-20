from TicTacToe import TicTacToe
import pygame
import numpy as np
from Graphics import *
import random
import matplotlib.pyplot as plt
import torch

class Random_Agent_Advanced:
    """
    An advanced heuristic/random agent.
    
    In certain epochs (based on `random_step`), it will perform winning moves or block the
    opponent's winning moves. Otherwise, it makes random moves.
    Also contains graphing utilities to plot moving average trends of training results.
    """
    def __init__(self, player, env: TicTacToe, graphics: Graphics = None):
        self.env = env
        self.player = player
        self.graphics = graphics

    def get_action(self, events=None, state = None, epoch=100, train=False, random_step = 5):
        """
        Selects an action based on heuristics or random choice.
        If `epoch` is divisible by `random_step`, the agent checks for an immediate win or block opportunity.
        Otherwise, it falls back to a purely random legal move.
        
        Args:
            state (State): Current state. Defaults to environment state if None.
            epoch (int): Current epoch number.
            train (bool): Unused.
            random_step (int): Frequency at which heuristic checks are performed.
        Returns:
            tuple: (row, col) action selected.
        """
        if state is None:
            state = self.env.state
        board = state.board
        
        # Look for a winning move or a blocking move
        win_action = self.find_winning_action(board=board, player=self.player)
        block_action = self.find_winning_action(board=board, player=-self.player)
        
        # Apply heuristics conditionally based on the epoch number
        if epoch % random_step == 0:
            if win_action:
                return win_action
            if block_action :
                return block_action
                
        # Fall back to random action
        indices = np.where(board == 0)
        actions = list(zip(indices[0], indices[1]))
        action = random.choice(actions)
        return action

    def get_state_action (self, state, epoch = None):
        """Gets action and computes next state and reward."""
        action = self.get_action(state=state)
        next_state, reward = self.env.next_state(state, action)
        return action, reward, next_state

    def find_winning_action(self, board, player):
        """
        Find a winning move for the given player on a Tic Tac Toe board using NumPy operations.
        Looks for rows, columns, or diagonals where the sum of cells is equal to 2 * player
        (meaning 2 cells are occupied by the player and 1 is empty).
        
        Args:
            board (numpy.ndarray): A 3x3 numpy array representing the board.
                                0: empty, 1: X, -1: O
            player (int): The player number (1 for X, -1 for O).
        
        Returns:
            tuple: (row, col) of the winning move, or None if no such move exists.
        """
        # Check rows for winning/blocking opportunity
        row_sums = np.sum(board, axis=1)
        for row in np.where(row_sums == 2 * player)[0]:
            col = np.where(board[row, :] == 0)[0]
            if col.size > 0:
                return row.item(), col[0].item()
        
        # Check columns for winning/blocking opportunity
        col_sums = np.sum(board, axis=0)
        for col in np.where(col_sums == 2 * player)[0]:
            row = np.where(board[:, col] == 0)[0]
            if row.size > 0:
                return row[0].item(), col.item()

        # Check main diagonal (top-left to bottom-right)
        main_diag = board.diagonal()
        if np.sum(main_diag) == 2 * player:
            pos = np.where(main_diag == 0)[0]
            if pos.size > 0:
                return pos[0].item(), pos[0].item()

        # Check anti-diagonal (top-right to bottom-left)
        anti_diag = np.fliplr(board).diagonal()
        if np.sum(anti_diag) == 2 * player:
            pos = np.where(anti_diag == 0)[0]
            if pos.size > 0:
                return pos[0].item(), 2 - pos[0].item()

        # No winning/blocking move found
        return None
    
    def plot_normalized_results(self, results, figure=1, alpha  = 0.3):
        """
        Smooths and plots training statistics (wins, losses, ties).
        
        Args:
            results (list): List of [wins, losses, ties] sublists.
            figure (int): Matplotlib figure identifier.
            alpha (float): Smoothing factor for exponential moving average.
        """
        # delete first zeros
        results.pop(0)

        # Transpose the data to get columns as separate lists: wins, losses, ties
        columns = list(zip(*results))

        # Apply exponential moving average to smooth the curves
        columns[0] = self.exponential_moving_average(columns[0], alpha)
        columns[1] = self.exponential_moving_average(columns[1], alpha)
        columns[2] = self.exponential_moving_average(columns[2], alpha)

        # Plot each category
        x = range(len(results))  # X-axis values (row indices representing blocks of games)
        
        plt.figure(figure)
        plt.plot(x, columns[0], label="wins")
        plt.plot(x, columns[1], label="losses")
        plt.plot(x, columns[2], label="ties")

        plt.legend()
        plt.xlabel("Games (100)")
        plt.ylabel("Results")
        plt.title("Results for every 100 Games")
    
    def exponential_moving_average(self, data, alpha=0.3):
        """Computes exponential moving average (EMA) to smooth noisy plotting data."""
        ema = [data[0]]  # Start with the first value
        for value in data[1:]:
            ema.append(alpha * value + (1 - alpha) * ema[-1])
        return ema


    def __call__(self, events=None, state=None):
        return self.get_action(events=events, state = state)

if __name__ == '__main__':
    # Script entry point to plot results files directly
    player = Random_Agent_Advanced(player=-1, env=None)
    results = torch.load(f"Data/results_2.pth")
    player.plot_normalized_results(results,alpha=0.1)
    plt.show()