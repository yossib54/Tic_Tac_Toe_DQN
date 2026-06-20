import pygame
from State import State

FPS = 60 # Frames per second limit

# Window dimensions
WIDTH, HEIGHT = 300, 400
ROWS, COLS = 3, 3
SQUARE_SIZE = 100
LINE_WIDTH = 2

# Surface dimensions
# Header surface (top 100px) displays status messages (e.g., current player turn or game outcome)
H_WIDTH, H_HEIGHT = 300, 100
# Main board surface (bottom 300px) displays the Tic-Tac-Toe grid and pieces
M_WIDTH, M_HEIGHT = 300, 300

# Color constants in RGB format
RED = (255, 0, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (0, 0, 255)
LIGHTGRAY = (211,211,211)
GREEN = (0, 128, 0)
CADETBLUE1 = (152,245,255)

class Graphics:
    """
    Handles all visual rendering using Pygame.
    Splits the display window into a header surface and a main board surface.
    """
    def __init__(self):
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.header_surf = pygame.Surface((H_WIDTH, H_HEIGHT))
        self.main_surf = pygame.Surface((M_WIDTH, M_HEIGHT))
        pygame.display.set_caption('Tic Tac Toe')
        self.load_img()

    def draw (self, state: State):
        """
        Clears surfaces, draws the grid lines and pieces, writes status text,
        and updates the display.
        
        Args:
            state (State): Game state to draw.
        """
        # Fill backgrounds
        self.header_surf.fill(CADETBLUE1)
        self.main_surf.fill(LIGHTGRAY)
        
        self.draw_Lines()
        self.draw_pieces(state)

        # Determine and write status message based on game state
        if state.end_of_game == 1:
            self.write('Player X win')
        elif state.end_of_game == -1:
            self.write('Player O win')
        elif state.end_of_game == 2:
            self.write('Tie')
        else:
            if state.player == 1:
                self.write('Player X')
            else:
                self.write('Player O')

        # Blit (copy) surfaces to the main screen
        # Header is placed at (0,0); Main board is offset by 100px downwards
        self.screen.blit(self.header_surf, (0,0))
        self.screen.blit(self.main_surf, (0,100))
        pygame.display.update()

    def draw_Lines(self):
        """Draws grid lines dividing the 3x3 board."""
        for i in range(ROWS):
            # Vertical lines
            pygame.draw.line(self.main_surf, BLACK, (i * SQUARE_SIZE, 0), 
                             (i * SQUARE_SIZE , WIDTH), width=LINE_WIDTH)
            # Horizontal lines
            pygame.draw.line(self.main_surf, BLACK, (0, i * SQUARE_SIZE), 
                             (HEIGHT, i * SQUARE_SIZE ), width=LINE_WIDTH)

    def write(self, txt):
        """Writes status text onto the header surface."""
        font = pygame.font.SysFont("Arial", 36)
        txt_surf = font.render(txt, True, BLACK)
        self.header_surf.blit(txt_surf, (10,10))

    def draw_pieces(self, state: State):
        """Iterates through the board matrix and draws X/O pieces."""
        board = state.board
        for row in range(ROWS):
            for col in range(COLS):
                if board[row,col]!=0:
                    self.draw_piece((row,col), board[row,col])

    def draw_piece(self, row_col, player):
        """Blits the appropriate X/O image onto the board at specific coordinates."""
        if player == 1:
            img = self.x_img
        elif player == -1:
            img = self.o_img

        x, y = self.calc_pos(row_col)

        # Offsets by 10 pixels to center the 80x80 image within the 100x100 square
        self.main_surf.blit(img,(x+10, y+10))

    def calc_row_col (self, pos):
        """
        Translates a mouse click coordinate (x, y) into board (row, col) indices.
        
        Args:
            pos (tuple): (x, y) mouse coordinates.
        Returns:
            tuple: (row, col) index, or None if click is on the header surface (y < 100).
        """
        x, y = pos
        if y < 100:
            return None
        row = (y-H_HEIGHT) // SQUARE_SIZE
        col = x // SQUARE_SIZE
        return row, col

    def calc_pos (self, row_col):
        """Translates board coordinates (row, col) into raw pixel offsets (x, y) relative to main surface."""
        row, col = row_col
        x = col * SQUARE_SIZE
        y = row * SQUARE_SIZE
        return x, y

    def load_img (self):
        """Loads and scales visual assets (X/O images)."""
        x_img = pygame.image.load("img/x_img.png")
        o_img = pygame.image.load("img/o_img.png") 
        self.x_img = pygame.transform.scale(x_img, (80, 80))
        self.o_img = pygame.transform.scale(o_img, (80, 80))

    def __call__(self, state):
        """Callable convenience entry point."""
        self.draw(state)