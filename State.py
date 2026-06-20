import numpy as np
import torch

class State:
    """
    Represents the state of a Tic-Tac-Toe game.
    
    Attributes:
        board (np.ndarray): A 3x3 numpy array representing the board. 
                            0 for empty, 1 for Player X, -1 for Player O.
        player (int): The current player's turn (1 for X, -1 for O).
        end_of_game (int): Status of the game: 
                           0 = ongoing, 1 = Player X wins, -1 = Player O wins, 2 = Draw.
    """
    def __init__(self, board = None, player = 1):
        if board is not None:
            self.board = board
        else:
            self.board = self.init_board()
        self.player = player
        self.end_of_game = 0

    def init_board(self):
        """Initializes an empty 3x3 board representation with zeros."""
        board = np.zeros((3,3))
        return board
    
    def reset (self):
        """Resets the state to an empty board, starting with Player 1 (X)."""
        self.board = self.init_board()
        self.player = 1
        self.end_of_game = 0

    def switch_players (self):
        """Switches the current player turn from 1 to -1 or vice versa."""
        if self.player == 1:
            self.player = -1
        else:
            self.player = 1

    def toTensor (self, device = torch.device('cpu')):
        """
        Converts the 3x3 board representation into a flat 1D PyTorch tensor.
        
        Args:
            device (torch.device): Device to place the tensor on.
        Returns:
            torch.Tensor: A 1D tensor of size 9 representing the board.
        """
        array = self.board.reshape(-1)
        tensor = torch.tensor(array, dtype=torch.float32, device=device)
        return tensor
    
    @staticmethod
    def tensorToState (state_tensor, player = 1):
        """
        Reconstructs a State object from a flat board tensor.
        
        Note: Fixed typo '[staticmethod]' to '@staticmethod'.
        
        Args:
            state_tensor (torch.Tensor): A flat tensor representing the board.
            player (int): Player whose turn it is.
        Returns:
            State: A new State instance.
        """
        board = state_tensor.reshape([3,3]).cpu().numpy()
        return State(board, player)

    def __eq__(self, other) ->bool:
        """Compares two State objects based on their boards."""
        return np.equal(self.board, other.board).all()

    def __hash__(self) -> int:
        """Generates a hash for the State object using the board representation."""
        return hash(repr(self.board))
    
    def copy (self):
        """Creates a deep copy of the State object."""
        newBoard = np.copy(self.board)
        return State(board=newBoard, player=self.player)
    
    def __str__(self) -> str:
        return str(self.board)