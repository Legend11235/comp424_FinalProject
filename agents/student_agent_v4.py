"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, state_key, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

WIN = 1000000
TIME_MARGIN = 0.25

# Evaluation Weights
# Base line score from player p's perspective:
#   (number of p's top pieces on the line) ** LINE_EXP  /  (W_SMALL ** ns * W_MEDIUM ** nm * W_LARGE ** nl)
# where ns, nm, nl count the opponent's top pieces of each size on that line.
LINE_EXP = 3
W_SMALL = 1.328
W_MEDIUM = 2.659
W_LARGE = 4.837
W_MOVE_COST = 0.177 # Multiplier on the cheapest "move cost" (support + defense) of upgrading a line from n to n + 1 pieces.
W_BLOCKED = 1 # Multipler on lines that cannot be upgraded (i.e. blocked by a large piece); set to 1, which means off (this feature did not meaningfully impact results)
ENEMY_DIVISOR = (1.0 / W_SMALL, 1.0 / W_MEDIUM, 1.0 / W_LARGE) # Precomputed from the weights above: index by piece size (SMALL, MEDIUM, LARGE).
INF = float("inf")

# Max entries for the 'best' and 'evaluations' caches
MAX_BEST = 200000
MAX_EVALUATIONS = 300000

class TimeoutError(Exception):
    """Raised when the agent runs out of time."""
    pass

@register_agent("student_agent_v4")          # CHANGED - make sure to change back if this becomes student_agent.py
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

        # Eval cache, keyed by board + reserves (the eval reads both: a piece in reserve costs nothing to play)
        self.evaluations = {}

        # Track all lines that do NOT have an obstacle ("live" lines)
        self.live = None

        # For each depth we keep the last 2 moves that caused a cutoff; "killer moves"
        self.killers = {}

    def setup_lines(self, board):
        """Once per game: determine which lines do not pass through the obstacle ("live lines")"""
        # Find the obstacle, model it as a flattened cell
        r, c = np.argwhere(board[:, :, 0] == OBSTACLE)[0]
        obstacle = r * BOARD_SIZE + c

        self.live = []
        for line in LINES[WIN_LENGTH]:
            cells = tuple(rr * BOARD_SIZE + cc for rr, cc in line)
            if obstacle in cells:
                # This is not a live line
                continue
            self.live.append(cells)

    def step(self, board, reserves, player, opponent):
        """Returns the best move."""
        self.deadline = time.perf_counter() + STEP_TIME_LIMIT - TIME_MARGIN
        self.trim_caches()
        self.killers = {}
        if self.live is None: self.setup_lines(board)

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

    def trim_caches(self):
        """Trim best move and evaluation caches when they get too large"""
        if len(self.evaluations) > MAX_EVALUATIONS:
            self.evaluations = dict(list(self.evaluations.items())[-MAX_EVALUATIONS // 2:])
        if len(self.best) > MAX_BEST:
            self.best = dict(list(self.best.items())[-MAX_BEST // 2:])

    def get_move_order(self, moves, key, count):
        """Order the indicies of the moves such that promising moves (last best, killer moves) are tried first."""
        order = []
        entry = self.best.get(key)
        best = entry[0] if entry is not None else None

        # First move to try: the last best move
        if best is not None:
            order.append(best)

        # Next move to try: previous killer moves (at this depth) if said move is legal (not legal => not present in moves; ValueError)
        for killer in self.killers.get(count, []):
            try:
                i = moves.index(killer)
            except ValueError:
                continue
            if i not in order:
                order.append(i)

        # Add the rest of the moves
        order.extend(i for i in range(len(moves)) if i not in order)
        return order

    def add_killer(self, move, count):
        """Add a killer move, ensuring we track no more than 2"""
        killers = self.killers.setdefault(count, [])
        if move in killers:
            killers.remove(move)
        killers.insert(0, move)
        del killers[2:]

    def check_time(self):
        """Throws if agent is out of time"""
        if time.perf_counter() > self.deadline:
            raise TimeoutError()

    def lookup(self, key, depth, alpha, beta, count):
        """See if a valid value -- or more promising values of alpha or beta -- have been cached at this node"""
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
                    # The value is guaranteed to be above our window: acts like a cutoff
                    if value >= beta:
                        return beta, alpha, beta
                    alpha = max(alpha, value)
                if flag == "AT_MOST":
                    # The value is guaranteed to be below our window: acts like a fail-low
                    if value <= alpha:
                        return alpha, alpha, beta
                    beta = min(beta, value)

        return None, alpha, beta

    def search_root(self, board, reserves, player, opponent, depth):
        """Search start; treats the very first move as a MAX node and initiates alpha-beta search"""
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
                return self.evaluate(board, reserves, player, opponent)

            key = state_key(board, reserves, opponent)

            short_circuit_value, alpha, beta = self.lookup(key, depth, alpha, beta, count)
            if short_circuit_value is not None:
                return short_circuit_value

            moves = get_valid_moves(board, reserves, opponent)
            if not moves:
                return WIN - count
            order = self.get_move_order(moves, key, count)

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
                    self.add_killer(moves[i], count)
                    break

            self.best[key] = (best_move, beta, depth - count, flag)
            return beta

    def max_value(self, board, reserves, player, opponent, alpha, beta, count, depth):
        """Player's turn: MaxValue(s, alpha, beta) from the slides."""
        self.check_time()
        terminal = self.terminal_test(board, opponent, player, count)
        if terminal is not None:
            return terminal

        if count >= depth:
            return self.evaluate(board, reserves, player, opponent)

        key = state_key(board, reserves, player)

        short_circuit_value, alpha, beta = self.lookup(key, depth, alpha, beta, count)
        if short_circuit_value is not None:
            return short_circuit_value

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return -WIN + count
        order = self.get_move_order(moves, key, count)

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
                self.add_killer(moves[i], count)
                break

        self.best[key] = (best_move, alpha, depth - count, flag)
        return alpha

    def after(self, board, reserves, player, move):
        """Return board position after `player` plays `move`. The original arrays are not changed."""
        updated_board, updated_reserves = copy_state(board, reserves)
        # this is essentially execute_move() from the helpers without the move validity check. We only ever consider valid moves
        # so we don't need this check
        if move.src is None:
            updated_reserves[player, move.size] -= 1
        else:
            updated_board[move.src[0], move.src[1], move.size] = EMPTY
        updated_board[move.dest[0], move.dest[1], move.size] = player
        return updated_board, updated_reserves

    def terminal_test(self, board, last_mover, player, count):
        """Check is a state is a win for either player. Deeper wins are worth slightly less"""
        winner = check_winner(board, last_mover)
        if winner == 0:
            return None
        if winner == player:
            return WIN - count
        return -WIN + count

    def evaluate(self, board, reserves, player, opponent):
        """Evaluation function to compute the estimated value of a leaf node encountered"""
        key = board.tobytes() + reserves.tobytes()
        cached = self.evaluations.get(key)
        if cached is not None:
            return cached
        
        res = reserves.tolist()
        n = BOARD_SIZE * BOARD_SIZE
        
        # lift_costs[cell]: cost of lifting the top piece on this cell, summed over every live line through the cell
        lift_costs = [0.0] * n
        top_owners, under_owners = [EMPTY] * n, [EMPTY] * n
        top_sizes, under_sizes = [-1] * n, [-1] * n
        cell = 0
        
        for row in board.tolist():
            for stack in row:
                if stack[0] == OBSTACLE:
                    top_owners[cell] = OBSTACLE
                else:
                    for s in (LARGE, MEDIUM, SMALL):
                        if stack[s] == 0: continue
                        if top_owners[cell] == EMPTY:
                            # First owner encountered is the owner of the largest piece on the stack (the top)
                            top_owners[cell], top_sizes[cell] = stack[s], s
                        else:
                            # Second owner encountered is the owner of the piece under the top; dont care beyond this
                            under_owners[cell], under_sizes[cell] = stack[s], s
                            break
                cell += 1

        player_upgrade_size_req = [0] * len(self.live)
        opponent_upgrade_size_req = [0] * len(self.live)
        base_line_costs = [[0.0, 0.0, 0.0] for _ in self.live]

        for i, line in enumerate(self.live):
            # index 0 never used; players are valued as 1 or 2
            k = [0] * 3
            m = [1] * 3

            # First pass: compute the base line score parameters k and m for the opponent and player
            # (Base line score = k^3 * m, k = num. pieces, m = opponent presence (<= 1) penalty/multiplier)
            player_smallest = LARGE
            opponent_smallest = LARGE
            for cell in line:
                if top_owners[cell] == player:
                    k[player] += 1
                    m[opponent] *= ENEMY_DIVISOR[top_sizes[cell]]
                    player_smallest = min(player_smallest, top_sizes[cell])
                elif top_owners[cell] == opponent:
                    k[opponent] += 1 
                    m[player] *= ENEMY_DIVISOR[top_sizes[cell]]
                    opponent_smallest = min(opponent_smallest, top_sizes[cell])
                else:
                    player_smallest, opponent_smallest = SMALL - 1, SMALL - 1
            player_upgrade_size_req[i] = opponent_smallest + 1
            opponent_upgrade_size_req[i] = player_smallest + 1

            base_line_costs[i][player] = k[player] ** 3 * m[player]
            base_line_costs[i][opponent] = k[opponent] ** 3 * m[opponent]
            
            for cell in line:
                # o = the player on top, assuming the cell is not empty...
                o = top_owners[cell]
                # Skip: empty cells, no board moves, or o still has this size in reserve (then a reserve piece is free)
                if o == EMPTY or not ALLOW_MOVES or res[o][top_sizes[cell]] > 0: continue

                # x = the other player
                x = o % 2 + 1

                o_new_base = base_line_costs[i][o]
                x_new_base = base_line_costs[i][x]
                if under_sizes[cell] == -1:
                    # No piece underneath; o loses a piece, x's penalty no longer considers this piece
                    o_new_base = (k[o] - 1) ** 3 * m[o]
                    x_new_base = (k[x]) ** 3 * m[x] / ENEMY_DIVISOR[top_sizes[cell]]
                elif o == under_owners[cell]:
                    # No ownership change, but the piece is smaller and thus x's penalty is smaller
                    x_new_base = k[x] ** 3 * m[x] / ENEMY_DIVISOR[top_sizes[cell]] * ENEMY_DIVISOR[under_sizes[cell]]
                else:
                    # o's new base cost: one less piece (k - 1), and the under piece's size is included in m
                    o_new_base = (k[o] - 1) ** 3 * m[o] * ENEMY_DIVISOR[under_sizes[cell]]
                    # x's new base cost: one more piece (k + 1), and the top piece's size is removed from m
                    x_new_base = (k[x] + 1) ** 3 * m[x] / ENEMY_DIVISOR[top_sizes[cell]]
                    # Both of these are bad for o. Add it to the move cost of this cell. Note that this is actually
                    # the move cost for o's top piece -- tracking per cell is just cleaner

                # o's new base can only be worse (lifted a piece) and x's new base can only be better (o lost a piece and/or revealed x's piece)
                lift_costs[cell] += (base_line_costs[i][o] - o_new_base) + (x_new_base - base_line_costs[i][x])

        # Determine the cells that are owned by each player (i.e. the player has a top piece on that cell)
        # Sort the cells in order of increasing lift cost of said top piece
        pieces = [None, [], []]
        for cell in range(n):
            if top_owners[cell] == PLAYER_1 or top_owners[cell] == PLAYER_2:
                pieces[top_owners[cell]].append(cell)
        pieces[1].sort(key=lift_costs.__getitem__)
        pieces[2].sort(key=lift_costs.__getitem__)

        # Determine the largest size of piece player p still has in reserve (-1 if none)
        max_reserve = [None, -1, -1]
        for p in (PLAYER_1, PLAYER_2):
            for s in (LARGE, MEDIUM, SMALL):
                if res[p][s] > 0:
                    max_reserve[p] = s
                    break

        total = [0, 0.0, 0.0]
        for i in range(len(self.live)):
            for p, req in ((player, player_upgrade_size_req[i]), (opponent, opponent_upgrade_size_req[i])):
                b = base_line_costs[i][p]
                if b == 0.0: continue
                cost = INF
                if req <= max_reserve[p]:
                    # A big enough piece is in the reserve - no upgrade cost
                    cost = 0.0
                elif req <= LARGE:
                    line = self.live[i]
                    # Cheapest lift cost is that of the first big enough piece in pieces[p] (sorted by ascending cost)
                    for cell in pieces[p]:
                        if top_sizes[cell] >= req and cell not in line:
                            cost = lift_costs[cell]
                            break
                if cost == INF:
                    b *= W_BLOCKED
                else:
                    b = max(0.0, b - W_MOVE_COST * cost)
                total[p] += b

        score = total[player] - total[opponent]
        self.evaluations[key] = score
        return score