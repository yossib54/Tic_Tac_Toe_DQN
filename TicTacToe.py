from State import State
import numpy as np

class TicTacToe:
    """
    Implements the rules and state transitions of the Tic-Tac-Toe game.
    """
    def __init__(self, state: State = None):
        if state:
            self.state : State = state
        else:
            self.state = State()

    def move (self, action):
        """
        Executes a move on the game board in-place.
        
        Args:
            action (tuple): (row, col) coordinates of the cell to move to.
        """
        self.state.board[action] = self.state.player
        self.switch_players(self.state)
        self.end_of_game(self.state)
   
    def legal (self, state:State, action):
        """
        Checks if a specific action is legal (i.e. the chosen cell is empty).
        
        Args:
            state (State): Current game state.
            action (tuple): (row, col) coordinates.
        Returns:
            bool: True if the cell is empty (contains 0), False otherwise.
        """
        if state.board[action]==0:
            return True
        return False
    
    def legal_actions (self, state):
        """
        Returns a list of all legal actions (empty spots) in the current state.
        
        Args:
            state (State): Current game state.
        Returns:
            list: List of (row, col) tuples representing free board positions.
        """
        board = state.board
        indices = np.where(board == 0)
        actions = list(zip(indices[0], indices[1]))
        return actions

    def next_state (self, state: State, action):
        """
        Computes the next state and corresponding reward without altering the current state.
        This is a non-destructive lookup useful for planning and training.
        
        Args:
            state (State): Current game state.
            action (tuple): (row, col) coordinates of the move.
        Returns:
            tuple: (State, int) representing the next State and the immediate reward.
                   Reward is determined as follows:
                   - If game ends in a tie (status=2): reward = 0
                   - If game ends in X win (status=1) or O win (status=-1): reward = status
                   - If game is ongoing: reward = 0 (since status is 0)
        """
        next_state = state.copy()
        next_state.board[action] = state.player
        next_state.switch_players()
        self.end_of_game(next_state)
        if next_state.end_of_game == 2:
            reward = 0
        else:
            reward = next_state.end_of_game
        return next_state, reward

    def end_of_game (self, state: State):
        """
        Checks if the game has ended by checking rows, columns, diagonals, and empty spaces.
        Updates the `state.end_of_game` property with the result.
        
        Args:
            state (State): Game state to check.
        Returns:
            bool: True if the game is over, False otherwise.
        """
        board = state.board
        row_sum = np.sum(board, axis=1)
        col_sum = np.sum(board, axis=0)
        diagonals = [np.trace(board), np.trace(np.fliplr(board))]
        piece_num =  np.count_nonzero(board)
        
        # Player X (value 1) wins if any row, col, or diagonal sums to 3
        if 3 in row_sum or 3 in col_sum or 3 in diagonals:
            state.end_of_game = 1
            return True
        # Player O (value -1) wins if any row, col, or diagonal sums to -3
        if -3 in row_sum or -3 in col_sum or -3 in diagonals:
            state.end_of_game = -1
            return True
        # If all 9 spots are filled and no one has won, it's a tie (value 2)
        if piece_num == 9:
            state.end_of_game = 2
            return True
        return False
    
    def switch_players (self, state:  State):
        """
        Switches player turn on a specific State instance.
        
        Args:
            state (State): State on which to switch turn.
        """
        if state.player == 1:
            state.player = -1
        else:
            state.player = 1