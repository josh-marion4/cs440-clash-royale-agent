import numpy
import torch


class GameState:
    def __init__(self):
        self.state = torch.zeros(10, 32, 18, dtype=torch.float32) # TO-DO: hardcode datatype to proper float

    def build_initial_state(self):
        # TO-DO: Standardize appropriate values
        full_arena = self._get_arena(type='full')
        user_arena = self._get_arena(type='user')
        opp_arena = self._get_arena(type='opponent')
        tower_health = self._get_tower_health()
        time = self._get_time()
        elixir = self._get_elixir()

        self._print_matrices([full_arena,
                              user_arena,
                              opp_arena,
                              tower_health,
                              time, 
                              elixir])

    def _get_arena(self, type='user'):
        back_row = [0 for _ in range(6)] + [1 for _ in range(6)] + [0 for _ in range(6)]
        king_tower = [1 for _ in range(7)] + [0 for _ in range(4)] + [1 for _ in range(7)]
        princess_tower = [1, 1, 0, 0, 0] + [1 for _ in range(8)] + [0, 0, 0, 1, 1]
        open_tiles = [1 for _ in range(18)]
        river = [0 for _ in range(18)]

        rows = (
            [river] * 1 +
            [open_tiles] * 7 +
            [princess_tower] * 3 +
            [king_tower] * 4 +
            [back_row] * 1 
        )

        single_half = torch.tensor(rows, dtype=torch.float32)

        if type == 'user':
            op_side = torch.zeros(16, 18, dtype=torch.float32)
            user_arena = torch.vstack([op_side, single_half])
            return user_arena
        elif type == 'opponent':
            op_side = torch.zeros(16, 18, dtype=torch.float32)
            opp_arena = torch.vstack([torch.flip(single_half, dims=[0]), op_side])
            return opp_arena
        elif type == 'full':
            full_arena = torch.vstack([torch.flip(single_half, dims=[0]), single_half])
            return full_arena
        else:
            raise ValueError

    def _get_tower_health(self, king_adj=4824, princ_adj_1=3052, princ_adj_2=3052):
        non_tower = [0 for _ in range(18)]
        king_tower = [0 for _ in range(7)] + [king_adj for _ in range(4)] + [0 for _ in range(7)]
        princess_tower = [0, 0] + [princ_adj_1 for _ in range(3)] + [0 for _ in range(8)] + [princ_adj_2 for _ in range(3)] + [0, 0]

        rows = (
            [non_tower] * 1 +
            [king_tower] * 4 +
            [princess_tower] * 3 +
            [non_tower] * 16 +
            [princess_tower] * 3 +
            [king_tower] * 4 +
            [non_tower] * 1
        )

        return torch.tensor(rows, dtype=torch.float32)

    def _get_time(self, time=180):
        return torch.full((32, 18), fill_value=time, dtype=torch.float32)

    def _get_elixir(self, elixir=5):
        return torch.full((32, 18), fill_value=elixir, dtype=torch.float32)

    def _print_matrices(self, tensors):
        for t in tensors:
            print(t.size())
            print(t)
            print("\n" * 2)


state = GameState()
state.build_initial_state()

