"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

STEP_SCORE = {1: 1000, 2:500, 3:10, 4:0}
CUTOFF = 2
WIN = 1000000

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    '''
    # Defualt random strategy
    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return random_move(board, reserves, player)
    '''

    def step(self, board, reserves, player, opponent):
        """Returns the best move."""
        start_time = time.perf_counter()
        return self.search_root(board, reserves, player, opponent)

    def time_remaining(self, start_time):
        """Returns if there is time remaining to make a move"""
        return time.perf_counter() - start_time < STEP_TIME_LIMIT

    def search_root(self, board, reserves, player, opponent):
        best_move = None
        best_value = float("-inf")
        alpha = float("-inf")
        beta = float("inf")

        for move in get_valid_moves(board, reserves, player):
            board_after_move, reserves_after_move = self.after(board, reserves, player, move)
            value = self.min_value(board_after_move, reserves_after_move, player, opponent, alpha, beta, 1)
            if value > best_value:
                best_value = value
                best_move = move
            alpha = max(alpha, best_value)

        return best_move

    # pasted from greedy_agent.py
    def after(self, board, reserves, player, move):
        """Return the position after `player` plays `move`. The original arrays are not changed.

        Takes:  board, reserves - the position before the move.
                player          - the player who moves, 1 or 2.
                move            - a legal Move for that player.
        Returns: (board, reserves), new arrays with the move played.
        Example: b2, r2 = after(board, reserves, 1, Move(None, (0, 0), LARGE))
        """
        b, r = copy_state(board, reserves)
        execute_move(b, r, player, move)
        return b, r

    def max_value(self, board, reserves, player, opponent, alpha, beta, count):
        """Our turn: MaxValue(s, alpha, beta) from the slides."""

        terminal = self.terminal_test(board, opponent, player)
        if terminal is not None:
            return terminal
        
        if count == CUTOFF:
            return self.evaluate(board, player, opponent)
        
        for move in get_valid_moves(board, reserves, player):
            board_after_move, reserves_after_move = self.after(board, reserves, player, move)
            alpha = max(alpha, self.min_value(board_after_move, reserves_after_move, player, opponent, alpha, beta, count + 1))
            if alpha >= beta:
                return beta
            
        return alpha

    def min_value(self, board, reserves, player, opponent, alpha, beta, count):
        """Opponent's turn: MinValue(s, alpha, beta) from the slides."""

        terminal = self.terminal_test(board, player, player)
        if terminal is not None:
            return terminal
        
        if count == CUTOFF:
            return self.evaluate(board, player, opponent)
        
        for move in get_valid_moves(board, reserves, opponent):
            board_after_move, reserves_after_move = self.after(board, reserves, opponent, move)
            beta = min(beta, self.max_value(board_after_move, reserves_after_move, player, opponent, alpha, beta, count + 1))
            if alpha >= beta:
                return alpha
        return beta

    def terminal_test(self, board, last_mover, player):
        winner = check_winner(board, last_mover)
        if winner == 0:
            return None
        if winner == player:
            return WIN
        return -WIN

    '''
    def result(self, board, reserves, player, mv):
        """Return copies of (board, reserves) with mv played."""
        pass

    def terminal_value(self, board, last_mover, depth):
        """Score if the last move ended the game, else None."""
        pass
    '''

    def evaluate(self, board, player, opponent):
            """Heuristic score of a position (issue #2)."""
            owners, sizes = top_view(board)
            score = 0
    
            for l in LINES[WIN_LENGTH]:
                # how many of our top pices on this line
                mine = 0
                # how many of opponent pices on this line
                theirs = 0
                blocked = False
                for(row, col) in l:
                    if owners[row, col] == player:
                        mine += 1
                    elif owners[row, col] == opponent:
                        theirs += 1
                    elif owners[row, col] == OBSTACLE:
                        blocked = True
                if blocked:
                    continue
                if mine > 0 and theirs > 0:
                    continue
    
                if mine > 0:
                    score += STEP_SCORE[4 - mine]
                elif theirs > 0:
                    score -= STEP_SCORE[4 - theirs]
    
            return score
                
    
                    
                    
    
    
            