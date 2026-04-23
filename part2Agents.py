from model import (
    Location,
    Portal,
    Wizard,
    Goblin,
    Crystal,
    WizardMoves,
    GoblinMoves,
    GameAction,
    GameState,
)
from agents import ReasoningWizard
from dataclasses import dataclass


class WizardGreedy(ReasoningWizard):
    # Given a GameState, returns the score of that GameState weighted by
    # distance to portal, distance to nearest crystal, the number of
    # goblins within 2 tiles, and the distance to the nearest goblin
    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        portal_loc = state.get_all_tile_locations(Portal)[0]
        goblin_locs = state.get_all_entity_locations(Goblin)
        crystal_locs = state.get_all_entity_locations(Crystal)
        
        if not wizard_locs:
            return -1000000
        
        wizard_loc = wizard_locs[0]

        if wizard_loc == portal_loc:
            return 1000000
        
        portal_distance = abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col)

        goblin_distances = []
        nearest_goblin = 1000
        close_goblins = 0
        if goblin_locs:
            for goblin in goblin_locs:
                g_dist = abs(wizard_loc.row - goblin.row) + abs(wizard_loc.col - goblin.col)
                goblin_distances.append(g_dist)
                if g_dist <= 2: 
                    close_goblins += 1
            nearest_goblin = min(goblin_distances)

        nearest_crystal = 0
        if crystal_locs:
            nearest_crystal = min(
                abs(wizard_loc.row - crystal.row) + abs(wizard_loc.col - crystal.col)
                for crystal in crystal_locs
            )
        score = state.score * 300 - portal_distance * 4 - nearest_crystal * 20
        score -= 20 * close_goblins + 50 / nearest_goblin
        return score

class WizardMiniMax(ReasoningWizard):
    max_depth: int = 2

    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        portal_loc = state.get_all_tile_locations(Portal)[0]
        goblin_locs = state.get_all_entity_locations(Goblin)
        crystal_locs = state.get_all_entity_locations(Crystal)
        
        if not wizard_locs:
            return -1000000
        
        wizard_loc = wizard_locs[0]

        if wizard_loc == portal_loc:
            return 1000000
        
        portal_distance = abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col)

        goblin_distances = []
        nearest_goblin = 1000
        close_goblins = 0
        if goblin_locs:
            for goblin in goblin_locs:
                g_dist = abs(wizard_loc.row - goblin.row) + abs(wizard_loc.col - goblin.col)
                goblin_distances.append(g_dist)
                if g_dist <= 2: 
                    close_goblins += 1
            nearest_goblin = min(goblin_distances)

        nearest_crystal = 0
        if crystal_locs:
            nearest_crystal = min(
                abs(wizard_loc.row - crystal.row) + abs(wizard_loc.col - crystal.col)
                for crystal in crystal_locs
            )
        score = state.score * 300 - portal_distance * 4 - nearest_crystal * 20
        score -= 20 * close_goblins + 50 / nearest_goblin
        return score

    def is_terminal(self, state: GameState) -> bool:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if not wizard_locs:
            return True
        portal_loc = state.get_all_tile_locations(Portal)[0]
        return wizard_locs[0] == portal_loc

    def react(self, state: GameState) -> WizardMoves:
        best_action = WizardMoves.STAY
        best_value = float('-inf')
        for action, result in self.get_successors(state):
            value = self.minimax(result, 1)
            if value > best_value:
                best_value = value
                best_action = action
        
        return best_action

    def minimax(self, state: GameState, depth: int):
        # game is over
        if self.is_terminal(state):
            return self.evaluation(state)
        
        # max depth reached
        active_entity = state.get_active_entity()
        if isinstance(active_entity, Wizard) and depth >= self.max_depth:
            return self.evaluation(state)
        
        # leaf node
        successors = self.get_successors(state)
        if not successors:
            return self.evaluation(state)
        
        # max
        if isinstance(active_entity, Wizard):
            value = float('-inf')
            for action, result in successors:
                value = max(value, self.minimax(result, depth + 1))
            return value
        
        # min
        value = float('inf')
        for action, result in successors:
            value = min(value, self.minimax(result, depth))
        return value

class WizardAlphaBeta(ReasoningWizard):
    max_depth: int = 2

    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        portal_loc = state.get_all_tile_locations(Portal)[0]
        goblin_locs = state.get_all_entity_locations(Goblin)
        crystal_locs = state.get_all_entity_locations(Crystal)
        
        if not wizard_locs:
            return -1000000
        
        wizard_loc = wizard_locs[0]

        if wizard_loc == portal_loc:
            return 1000000
        
        portal_distance = abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col)

        goblin_distances = []
        nearest_goblin = 1000
        close_goblins = 0
        if goblin_locs:
            for goblin in goblin_locs:
                g_dist = abs(wizard_loc.row - goblin.row) + abs(wizard_loc.col - goblin.col)
                goblin_distances.append(g_dist)
                if g_dist <= 2: 
                    close_goblins += 1
            nearest_goblin = min(goblin_distances)

        nearest_crystal = 0
        if crystal_locs:
            nearest_crystal = min(
                abs(wizard_loc.row - crystal.row) + abs(wizard_loc.col - crystal.col)
                for crystal in crystal_locs
            )
        score = state.score * 300 - portal_distance * 4 - nearest_crystal * 20
        score -= 20 * close_goblins + 50 / nearest_goblin
        return score

    def is_terminal(self, state: GameState) -> bool:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if not wizard_locs:
            return True
        portal_loc = state.get_all_tile_locations(Portal)[0]
        return wizard_locs[0] == portal_loc

    def react(self, state: GameState) -> WizardMoves:
        best_action = WizardMoves.STAY
        best_value = float('-inf')
        alpha = float('-inf')
        beta = float('inf')

        successors = list(self.get_successors(state))
        # maximization optimal when sorted highest to lowest
        successors.sort(key=lambda pair: self.evaluation(pair[1]), reverse=True)
        for action, result in successors:
            value = self.alpha_beta_minimax(result, 1, alpha, beta)
            if value > best_value:
                best_value = value
                best_action = action
            alpha = max(alpha, best_value)
        
        return best_action


    def alpha_beta_minimax(self, state: GameState, depth: int, alpha: float, beta: float):
        if self.is_terminal(state):
            return self.evaluation(state)
        
        active_entity = state.get_active_entity()
        if isinstance(active_entity, Wizard) and depth >= self.max_depth:
            return self.evaluation(state)
        
        successors = list(self.get_successors(state))
        if not successors:
            return self.evaluation(state)
        
        if isinstance(active_entity, Wizard):
            successors.sort(key=lambda pair: self.evaluation(pair[1]), reverse=True)
            value = float('-inf')
            for action, result in successors:
                value = max(value, self.alpha_beta_minimax(result, depth + 1, alpha, beta))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        
        successors.sort(key=lambda pair: self.evaluation(pair[1]))
        value = float('inf')
        for action, result in successors:
            value = min(value, self.alpha_beta_minimax(result, depth, alpha, beta))
            beta = min(beta, value)
            if beta <= alpha:
                break
        return value

class WizardExpectimax(ReasoningWizard):
    max_depth: int = 2

    def evaluation(self, state: GameState) -> float:
        wizard_locs = state.get_all_entity_locations(Wizard)
        portal_loc = state.get_all_tile_locations(Portal)[0]
        goblin_locs = state.get_all_entity_locations(Goblin)
        crystal_locs = state.get_all_entity_locations(Crystal)
        
        if not wizard_locs:
            return -1000000
        
        wizard_loc = wizard_locs[0]

        if wizard_loc == portal_loc:
            return 1000000
        
        portal_distance = abs(wizard_loc.row - portal_loc.row) + abs(wizard_loc.col - portal_loc.col)

        goblin_distances = []
        nearest_goblin = 1000
        close_goblins = 0
        if goblin_locs:
            for goblin in goblin_locs:
                g_dist = abs(wizard_loc.row - goblin.row) + abs(wizard_loc.col - goblin.col)
                goblin_distances.append(g_dist)
                if g_dist <= 2: 
                    close_goblins += 1
            nearest_goblin = min(goblin_distances)

        nearest_crystal = 0
        if crystal_locs:
            nearest_crystal = min(
                abs(wizard_loc.row - crystal.row) + abs(wizard_loc.col - crystal.col)
                for crystal in crystal_locs
            )
        score = state.score * 300 - portal_distance * 4 - nearest_crystal * 20
        score -= 20 * close_goblins + 50 / nearest_goblin
        return score

    def is_terminal(self, state: GameState) -> bool:
        wizard_locs = state.get_all_entity_locations(Wizard)
        if not wizard_locs:
            return True
        portal_loc = state.get_all_tile_locations(Portal)[0]
        return wizard_locs[0] == portal_loc

    def react(self, state: GameState) -> WizardMoves:
        best_action = WizardMoves.STAY
        best_value = float('-inf')
        for action, result in self.get_successors(state):
            value = self.expectimax(result, 1)
            if value > best_value:
                best_value = value
                best_action = action

        return best_action


    def expectimax(self, state: GameState, depth: int):
        if self.is_terminal(state):
            return self.evaluation(state)
        
        active_entity = state.get_active_entity()
        if isinstance(active_entity, Wizard) and depth >= self.max_depth:
            return self.evaluation(state)
        
        successors = self.get_successors(state)
        if not successors:
            return self.evaluation(state)
        
        if isinstance(active_entity, Wizard):
            value = float('-inf')
            for action, result in successors:
                value = max(value, self.expectimax(result, depth + 1))
            return value
        
        total = 0
        for action, result in successors:
            total += self.expectimax(result, depth)
        return total / len(successors)