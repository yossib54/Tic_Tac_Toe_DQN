import pygame
from Graphics import *
from TicTacToe import TicTacToe
from State import State
from Human_Agent import Human_Agent
from Random_Agent import Random_Agent
from DQN_Agent import DQN_Agent

# Path to loaded neural network parameters
PATH = "Data\DQN_PARAM_yossi.pth"

# Initialize Pygame and game environment components
pygame.init()
clock = pygame.time.Clock()
graphics = Graphics()
env = TicTacToe(State())

# Setup players
# Player 1 (X) is the trained DQN agent, set in evaluation mode (train=False)
player1 = DQN_Agent(player=1, parametes_path=PATH, train=False, env=env)
# Player 2 (O) is the interactive Human agent
player2 = Human_Agent(-1, env=env, graphics=graphics)

def main ():
    """
    Main interactive game loop where a human plays against the trained DQN.
    
    Processes Pygame events, requests moves from the active agent, updates the game state,
    switches turns, and resets the board upon game termination.
    """
    player = player1
    run = True
    
    while (run):
        events = pygame.event.get()
        # Handle window closure
        for event in events:
            if event.type == pygame.QUIT:
               run = False
               
        # Request action from active player
        action = player(events=events, state=env.state, train = False)
        
        if action:
            # Apply action to environment
            env.move(action)
            
            # Switch turn to the other player
            player = switch_players(player)
            
            # Check if game ended (1 for X win, -1 for O win, 2 for Tie)
            if env.state.end_of_game != 0:
                graphics(env.state)       # Update screen to show final move
                pygame.time.wait(2000)     # Display final state for 2 seconds
                env.state.reset()          # Reset board
                player = player1           # Set Player X to start the next game
                
        # Draw the current board state on the screen
        graphics(env.state)
        # Limit frame rate
        clock.tick(FPS)
    
def switch_players(player):
    """Utility to toggle between player agents."""
    if player == player1:
        return player2
    else:
        return player1

if __name__ == '__main__':
    main()
