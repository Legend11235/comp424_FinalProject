"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, state_key, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

STEP_SCORE = {1: 100, 2:30, 3:10, 4:0}
WIN = 1000000
TIME_MARGIN = 0.1 # we will want to tweak this, but this is an idea for "how will you avoid running out of time?"
WEIGHTS = {
    # line features
    "lines": 1,
    "line_weighted": 0, # same as line but bigger peices will count for more
    "valid_lines": 0, # lines that are blocked by pieces that can be gobbled
    "double_threat": 0,
    # piece features
    "covered": 0,
    "reveal_risk": 0,
    "top_piece_large": 0
}
TEMPO = 1.5  # a starting guess for the weight of whose player's turn it is

class TimeoutError(Exception):
    """Raised when the agent runs out of time."""
    pass

@register_agent("student_agent_v3")          # CHANGED - make sure to change back if this becomes student_agent.py
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

        # self.best keyed by state: self.best[state_key] = (move, value, depth_left, flag)
        # move is just the index of the best move in valid moves. Index i always points to the same move from the same state
        # flag = exact | at_least | at_most
        #  exact: value of the node was between alpha and beta
        #  at_least: value of the node was above beta; in this case we set the value TO beta
        #  at_most: value of the node was below alpha; set the value TO alpha
        self.best = {} 
        self.evaluations = {}
        

    def step(self, board, reserves, player, opponent):
        """Returns the best move."""
        self.deadline = time.perf_counter() + STEP_TIME_LIMIT - TIME_MARGIN

        # Once we call self.searchRoot, we only end up back here after an exception or a win. So we need to have a fallback move
        best_move = get_valid_moves(board, reserves, player)[0]
        depth = 1
        while True: 
            try:
                move, value = self.search_root(board, reserves, player, opponent, depth)
            except TimeoutError:
                break

            best_move = move

            # If we find a winning move, we can stop searching. Div. by 2 lets us evaluate two winning moves differently
            # while making sure they still have very high values: we might give a win that takes depth 1 a value of WIN,
            # but a move that takes depth n > 1 a value of WIN - const * n (shallow win preferred)
            if abs(value) >= WIN // 2:
                break
            depth += 1
        return best_move

    def get_move_order(self, moves, key,):
        # This is where we'd also specify that we want to try moves that have previously resulted in prunes first. Left out
        # for now as that means we'd have to call .index directly on moves given the "killer" moves
        order = []
        entry = self.best.get(key)
        best = entry[0] if entry is not None else None
        if best is not None:
            order.append(best)
        order.extend(i for i in range(len(moves)) if i != best)
        return order
    
    def check_time(self):
        """Throws if agent is out of time"""
        if time.perf_counter() > self.deadline:
            raise TimeoutError()

    def lookup(self, key, depth, alpha, beta, count):
        curr_best = self.best.get(key)
        if curr_best is not None and count > 0:
            _, value, d, flag = curr_best
            # If we've already searched at least depth_left past this node, we know we can trust the previous searches results
            # Here we can either return a value right away, or update our alpha or beta if the previous searched revealed a better number
            depth_left = depth - count
            if d >= depth_left:                        
                # Return right away if the value is already exact
                if flag == "EXACT":
                    return max(alpha, min(value, beta)), alpha, beta
                if flag == "AT_LEAST":
                    # "At least something above our range" is a contradiction
                    if value >= beta:
                        return beta, alpha, beta
                    alpha = max(alpha, value)
                if flag == "AT_MOST": 
                    # "At most something below our range" is a contradiction
                    if value <= alpha: 
                        return alpha, alpha, beta
                    beta = min(beta, value)

        return None, alpha, beta

    def search_root(self, board, reserves, player, opponent, depth):
        alpha = float("-inf")
        beta = float("inf")
        count = 0
        value = self.max_value(board, reserves, player, opponent, alpha, beta, count, depth)

        # We compute the key/moves here again even though they get computed in max_value. We could technically compute them
        # BEFORE the max/min call and pass it in
        key = state_key(board, reserves, player)
        best_move_idx = self.best[key][0]
        return get_valid_moves(board, reserves, player)[best_move_idx], value

    def min_value(self, board, reserves, player, opponent, alpha, beta, count, depth):
            """Opponent's turn: MinValue(s, alpha, beta) from the slides."""
            self.check_time()
            terminal = self.terminal_test(board, player, player, count)
            if terminal is not None:
                return terminal
            
            if count >= depth:
                return self.evaluate(board, player, opponent, opponent)
            
            key = state_key(board, reserves, opponent)

            short_circuit_value, alpha, beta = self.lookup(key, depth, alpha, beta, count)
            if short_circuit_value is not None: 
                return short_circuit_value

            moves = get_valid_moves(board, reserves, opponent)
            if not moves:
                return WIN - count
            order = self.get_move_order(moves, key)
            
            best_move = order[0]
            flag = "AT_LEAST" # Start off assuming we never find anything better than beta
            
            for i in order:
                board_after_move, reserves_after_move = self.after(board, reserves, opponent, moves[i])
                res = max(alpha, self.max_value(board_after_move, reserves_after_move, player, opponent, alpha, beta, count + 1, depth))
            
                if res < beta:
                    beta, best_move = res, i
                    flag = "EXACT" # We now know we can at least do as well as the original beta, and we haven't reached alpha
            
                if beta <= alpha: 
                    best_move = i
                    flag = "AT_MOST" # Value is AT MOST alpha
                    break
            
            self.best[key] = (best_move, beta, depth - count, flag)
            return beta

    def max_value(self, board, reserves, player, opponent, alpha, beta, count, depth):
        self.check_time()
        terminal = self.terminal_test(board, opponent, player, count)
        if terminal is not None:
            return terminal
        
        if count >= depth:
            return self.evaluate(board, player, opponent, player)

        key = state_key(board, reserves, player)

        short_circuit_value, alpha, beta = self.lookup(key, depth, alpha, beta, count)
        if short_circuit_value is not None: 
            return short_circuit_value

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return -WIN + count
        order = self.get_move_order(moves, key)

        best_move = order[0]
        flag = "AT_MOST" # Start off assuming we never find anything better than alpha
        
        for i in order:
            board_after_move, reserves_after_move = self.after(board, reserves, player, moves[i])
            res = min(self.min_value(board_after_move, reserves_after_move, player, opponent, alpha, beta, count + 1, depth), beta)

            if res > alpha:
                alpha, best_move = res, i
                flag = "EXACT" # We now know we can at least do as well as the original alpha, and we haven't reached beta

            if alpha >= beta: 
                best_move = i
                flag = "AT_LEAST" # Value is AT LEAST beta
                break
                
        self.best[key] = (best_move, alpha, depth - count, flag)
        return alpha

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

    def terminal_test(self, board, last_mover, player, count):
        winner = check_winner(board, last_mover)
        if winner == 0:
            return None
        if winner == player:
            return WIN - count
        return -WIN + count

    #### UPDATED EVAL

    def evaluate(self, board, player, opponent, to_move):
        """Heuristic score of a position (issue #2)."""
        key = (board.tobytes(), to_move)
        cached = self.evaluations.get(key)
        if cached is not None:
            return cached
        owners, sizes = top_view(board)
        score = 0

        for line in LINES[WIN_LENGTH]:
            mine = 0
            theirs = 0

            for row, col in line:
                owner = owners[row, col]
                if owner == OBSTACLE:
                    break
                if owner == player:
                    mine += 1
                elif owner == opponent:
                    theirs += 1
            else:  # runs only if the line has no obstacle
                difference = mine - theirs
                if difference > 0:
                    weight = TEMPO if to_move == player else 1
                    score += weight * STEP_SCORE[4 - difference]
                elif difference < 0:
                    weight = TEMPO if to_move == opponent else 1
                    score -= weight * STEP_SCORE[4 - abs(difference)]

        self.evaluations[key] = score
        return score