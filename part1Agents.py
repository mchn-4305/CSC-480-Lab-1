from model import (
    Location,
    Portal,
    EmptyEntity,
    Wizard,
    Goblin,
    Crystal,
    WizardMoves,
    GoblinMoves,
    GameAction,
    GameState,
)
from agents import WizardSearchAgent
import heapq
from dataclasses import dataclass


class WizardDFS(WizardSearchAgent):
    @dataclass(eq=True, frozen=True, order=True)
    class SearchState:
        wizard_loc: Location
        portal_loc: Location

    paths: dict[SearchState, list[WizardMoves]] = {}
    search_stack: list[SearchState] = []
    initial_game_state: GameState

    def search_to_game(self, search_state: SearchState) -> GameState:
        initial_wizard_loc = self.initial_game_state.active_entity_location
        initial_wizard = self.initial_game_state.get_active_entity()

        new_game_state = (
            self.initial_game_state.replace_entity(
                initial_wizard_loc.row, initial_wizard_loc.col, EmptyEntity()
            )
            .replace_entity(
                search_state.wizard_loc.row, search_state.wizard_loc.col, initial_wizard
            )
            .replace_active_entity_location(search_state.wizard_loc)
        )

        return new_game_state

    def game_to_search(self, game_state: GameState) -> SearchState:
        wizard_loc = game_state.active_entity_location
        portal_loc = game_state.get_all_tile_locations(Portal)[0]
        return self.SearchState(wizard_loc, portal_loc)

    def __init__(self, initial_state: GameState):
        self.start_search(initial_state)

    def start_search(self, game_state: GameState):
        self.initial_game_state = game_state

        initial_search_state = self.game_to_search(game_state)
        self.paths = {}
        self.paths[initial_search_state] = []
        self.search_stack = [initial_search_state]

    def is_goal(self, state: SearchState) -> bool:
        return state.wizard_loc == state.portal_loc

# Chooses the next DFS node to expand.
# If it is the goal, stores the solution path as the agent's plan.
# Otherwise, returns it in GameState form for successor generation.
    def next_search_expansion(self) -> GameState | None:
        if not self.search_stack:
            return None
        current_search_state = self.search_stack.pop()
        if self.is_goal(current_search_state):
            self.plan = list(reversed(self.paths[current_search_state]))
            return None
        return self.search_to_game(current_search_state)

# handles one DFS successor.
# skips already-visited states, otherwise store its path and adds it to the DFS frontier.
    def process_search_expansion(
        self, source: GameState, target: GameState, action: WizardMoves
    ) -> None:
        source_search_state = self.game_to_search(source)
        target_search_state = self.game_to_search(target)

        if target_search_state in self.paths:
            return
        self.paths[target_search_state] = self.paths[source_search_state] + [action]
        self.search_stack.append(target_search_state)


class WizardBFS(WizardSearchAgent):
    @dataclass(eq=True, frozen=True, order=True)
    class SearchState:
        wizard_loc: Location
        portal_loc: Location

    paths: dict[SearchState, list[WizardMoves]] = {}
    search_stack: list[SearchState] = []
    initial_game_state: GameState

    def search_to_game(self, search_state: SearchState) -> GameState:
        initial_wizard_loc = self.initial_game_state.active_entity_location
        initial_wizard = self.initial_game_state.get_active_entity()

        new_game_state = (
            self.initial_game_state.replace_entity(
                initial_wizard_loc.row, initial_wizard_loc.col, EmptyEntity()
            )
            .replace_entity(
                search_state.wizard_loc.row, search_state.wizard_loc.col, initial_wizard
            )
            .replace_active_entity_location(search_state.wizard_loc)
        )

        return new_game_state

    def game_to_search(self, game_state: GameState) -> SearchState:
        wizard_loc = game_state.active_entity_location
        portal_loc = game_state.get_all_tile_locations(Portal)[0]
        return self.SearchState(wizard_loc, portal_loc)

    def __init__(self, initial_state: GameState):
        self.start_search(initial_state)

    def start_search(self, game_state: GameState):
        self.initial_game_state = game_state

        initial_search_state = self.game_to_search(game_state)
        self.paths = {}
        self.paths[initial_search_state] = []
        self.search_stack = [initial_search_state]

    def is_goal(self, state: SearchState) -> bool:
        return state.wizard_loc == state.portal_loc

# chooses the next BFS node to expand in FIFO order.
# if it is the goal, stores the solution path as the agent's plan.
# otherwise, returns it in GameState form for successor generation.
    def next_search_expansion(self) -> GameState | None:
        if not self.search_stack:
            return None
        current_search_state = self.search_stack.pop(0)
        if self.is_goal(current_search_state):
            self.plan = list(reversed(self.paths[current_search_state]))
            return None
        return self.search_to_game(current_search_state)

# handles one BFS successor.
# skips already-visited states, otherwise stores its path and adds it to the BFS frontier.
    def process_search_expansion(
        self, source: GameState, target: GameState, action: WizardMoves
    ) -> None:
        source_search_state = self.game_to_search(source)
        target_search_state = self.game_to_search(target)

        if target_search_state in self.paths:
            return
        self.paths[target_search_state] = self.paths[source_search_state] + [action]
        self.search_stack.append(target_search_state)


class WizardAstar(WizardSearchAgent):
    @dataclass(eq=True, frozen=True, order=True)
    class SearchState:
        wizard_loc: Location
        portal_loc: Location

    paths: dict[SearchState, tuple[float, list[WizardMoves]]] = {}
    search_pq: list[tuple[float, SearchState]] = []
    initial_game_state: GameState

    def search_to_game(self, search_state: SearchState) -> GameState:
        initial_wizard_loc = self.initial_game_state.active_entity_location
        initial_wizard = self.initial_game_state.get_active_entity()

        new_game_state = (
            self.initial_game_state.replace_entity(
                initial_wizard_loc.row, initial_wizard_loc.col, EmptyEntity()
            )
            .replace_entity(
                search_state.wizard_loc.row, search_state.wizard_loc.col, initial_wizard
            )
            .replace_active_entity_location(search_state.wizard_loc)
        )

        return new_game_state

    def game_to_search(self, game_state: GameState) -> SearchState:
        wizard_loc = game_state.active_entity_location
        portal_loc = game_state.get_all_tile_locations(Portal)[0]
        return self.SearchState(wizard_loc, portal_loc)

    def __init__(self, initial_state: GameState):
        self.start_search(initial_state)

    def start_search(self, game_state: GameState):
        self.initial_game_state = game_state

        initial_search_state = self.game_to_search(game_state)
        self.paths = {}
        self.paths[initial_search_state] = 0, []
        self.search_pq = [(0, initial_search_state)]

    def is_goal(self, state: SearchState) -> bool:
        return state.wizard_loc == state.portal_loc

    def cost(self, source: GameState, target: GameState, action: WizardMoves) -> float:
        return 1

# estimates the remaining cost from the current state to the goal using Manhattan Distance
    def heuristic(self, target: GameState) -> float:
        search_state = self.game_to_search(target)
        return (
            abs(search_state.wizard_loc.row - search_state.portal_loc.row) + 
            abs(search_state.wizard_loc.col - search_state.portal_loc.col)
        )

# removes and returns the next A* state to expand from the pqueue
# skips any entries whose priority no longer matches the best known path cost
# if the best is the goal, converts its stored path into the final sequence
    def next_search_expansion(self) -> GameState | None:
        while self.search_pq:
            priority, current_search_state = heapq.heappop(self.search_pq)
            current_cost, current_path = self.paths[current_search_state]

            # f(n) = g(n) + h(n)
            expected_priority = current_cost + self.heuristic(self.search_to_game(current_search_state))

            if priority > expected_priority:
                continue
            if self.is_goal(current_search_state):
                self.plan = list(reversed(current_path))
                return None
            
            return self.search_to_game(current_search_state)
        return None

# processes one successor generated during A* search
# computes the new path cost and updates the target state only if this path is the first or cheapest found
# pushes the target into the priority queue using f(n) = g(n) + h(n)
    def process_search_expansion(
        self, source: GameState, target: GameState, action: WizardMoves
    ) -> None:
        source_search_state = self.game_to_search(source)
        target_search_state = self.game_to_search(target)
        source_cost, source_path = self.paths[source_search_state]
        step_cost = self.cost(source, target, action)
        new_cost = source_cost + step_cost
        new_path = source_path + [action]

        # if this state is new or a cheaper path has been found, push it
        if target_search_state not in self.paths or new_cost < self.paths[target_search_state][0]:
            self.paths[target_search_state] = (new_cost, new_path)
            priority = new_cost + self.heuristic(target)
            heapq.heappush(self.search_pq, (priority, target_search_state))

class CrystalSearchWizard(WizardSearchAgent):
# Uses A* search to find an optimal path that collects all crystals
# and then reaches the portal. The search state tracks the wizard location,
# the portal location, and the set of crystals that are still uncollected
    @dataclass(eq=True, frozen=True, order=True)
    class SearchState:
        wizard_loc: Location
        portal_loc: Location
        crystal_locs: tuple[Location, ...]
    
    paths: dict[SearchState, tuple[float, list[WizardMoves]]] = {}
    search_pq: list[tuple[float, SearchState]] = []
    initial_game_state: GameState

    def __init__(self, initial_state: GameState):
        self.start_search(initial_state)

    def cost(self, source: GameState, target: GameState, action: WizardMoves) -> float:
        return 1
    
    def search_to_game(self, search_state: SearchState) -> GameState:
        base_state = self.initial_game_state
        initial_wizard_loc = base_state.active_entity_location

        initial_wizard = base_state.get_active_entity()
        new_state = base_state.replace_entity(
            initial_wizard_loc.row, initial_wizard_loc.col, EmptyEntity()
        )

        for loc in base_state.get_all_entity_locations(Crystal):
            new_state = new_state.replace_entity(loc.row, loc.col, EmptyEntity())
        
        for loc in search_state.crystal_locs:
            new_state = new_state.replace_entity(loc.row, loc.col, Crystal())
        
        new_state = (
            new_state.replace_entity(
                search_state.wizard_loc.row, search_state.wizard_loc.col, initial_wizard)
                .replace_active_entity_location(search_state.wizard_loc)
        )
        return new_state
    

    def game_to_search(self, game_state: GameState) -> SearchState:
        wizard_loc = game_state.active_entity_location
        portal_loc = game_state.get_all_tile_locations(Portal)[0]
        crystal_locs = tuple(sorted(game_state.get_all_entity_locations(Crystal)))
        return self.SearchState(wizard_loc, portal_loc, crystal_locs)
    
    def start_search(self, game_state: GameState):
        self.initial_game_state = game_state

        initial_search_state = self.game_to_search(game_state)
        self.paths = {}
        self.paths[initial_search_state] = (0, [])
        self.search_pq = [(self.heuristic(initial_search_state), initial_search_state)]
    
    def is_goal(self, state: SearchState) -> bool:
        return len(state.crystal_locs) == 0 and state.wizard_loc == state.portal_loc
    
# estimates the remaining cost to collect the nearest crystal and reach the portal
# uses Manhattan Distance to nearest crystal as a lower bound on reaching a crystal 
# and weighs in lowest cost of getting from any crystal to the portal
    def heuristic(self, target: SearchState) -> float:
        # if no more crystals, returns manhattan distance to portal
        if not target.crystal_locs:
            return (
                abs(target.wizard_loc.row - target.portal_loc.row) +
                abs(target.wizard_loc.col - target.portal_loc.col)
            )
        # finds nearest crystal
        wizard_to_crystal = min(
            abs(target.wizard_loc.row - crystal.row) +
            abs(target.wizard_loc.col - crystal.col)
            for crystal in target.crystal_locs
        )
        # finds shortest path from a crystal to the portal
        crystal_to_portal = min(
            abs(crystal.row - target.portal_loc.row) +
            abs(crystal.col - target.portal_loc.col)
            for crystal in target.crystal_locs
        )
        return wizard_to_crystal + crystal_to_portal

# removes and returns the next A* crystal search state to expand
# finalizes optimal sequence if goal is found
# otherwise converts the search state back into a GameState
    def next_search_expansion(self) -> GameState | None:
        while self.search_pq:
            priority, current_search_state = heapq.heappop(self.search_pq)
            current_cost, current_path = self.paths[current_search_state]
            expected_priority = current_cost + self.heuristic(current_search_state)
            
            if priority != expected_priority:
                continue
            if self.is_goal(current_search_state):
                self.plan = list(reversed(current_path))
                return None
                
            return self.search_to_game(current_search_state)
        return None

# processes one successor discovered during crystal search
# updates the target state only if this path is the first or cheapest found
# then pushes it into the pqueue
    def process_search_expansion(
        self, source: GameState, target: GameState, action: WizardMoves
    ) -> None:
        source_search_state = self.game_to_search(source)
        target_search_state = self.game_to_search(target)

        source_cost, source_path = self.paths[source_search_state]
        new_cost = source_cost + self.cost(source, target, action)
        new_path = source_path + [action]

        if (target_search_state not in self.paths or new_cost < self.paths[target_search_state][0]):
            self.paths[target_search_state] = (new_cost, new_path)
            priority = new_cost + self.heuristic(target_search_state)
            heapq.heappush(self.search_pq, (priority, target_search_state))

class SuboptimalCrystalSearchWizard(CrystalSearchWizard):
    def heuristic(self, target: CrystalSearchWizard.SearchState) -> float:
        return 8 * super().heuristic(target)