import argparse
from collections import deque

pr_forw = [0.5, 0.3, 0.2]


def arg_par():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gridworld", required=True, help="Path to gridworld file")
    return parser.parse_args()


def grid_read(file_path):
    with open(file_path, "r") as f:
        grid = [line.strip().split() for line in f if line.strip()]
    return grid


def elem_fin(grid):
    start = goal = key = door = None
    for i, row in enumerate(grid):
        for j, cell in enumerate(row):
            if cell == "s":
                start = (i, j)
            elif cell == "g":
                goal = (i, j)
            elif cell == "k":
                key = (i, j)
            elif cell == "d":
                door = (i, j)
    return start, goal, key, door


def simulate_forward(grid, r, c, d, key_avail, all_dir, len_r, len_col):
    outcomes = []
    prob_rem = 1.0
    dr, dc = all_dir[d]
    upd_r, upd_c = r, c
    for steps, prob in zip([1, 2, 3], pr_forw):
        move_possible = True
        new_r, new_c = r, c
        for s in range(1, steps + 1):
            new_r = r + dr * s
            new_c = c + dc * s
            if not (0 <= new_r < len_r and 0 <= new_c < len_col):
                move_possible = False
                break
            cell = grid[new_r][new_c]
            if cell == "W" or (cell == "d" and not key_avail):
                move_possible = False
                break
            upd_r, upd_c = new_r, new_c
        if move_possible:
            new_key_avail = key_avail
            if grid[upd_r][upd_c] == "k":
                new_key_avail = 1
            outcomes.append(((upd_r, upd_c, d, new_key_avail), prob))
            prob_rem -= prob
        else:
            if (upd_r, upd_c) != (r, c):
                new_key_avail = key_avail
                if grid[upd_r][upd_c] == "k":
                    new_key_avail = 1
                outcomes.append(((upd_r, upd_c, d, new_key_avail), prob))
                prob_rem -= prob
            break

    if prob_rem > 1e-3:
        outcomes.append(((r, c, d, key_avail), prob_rem))
    return outcomes


def bfs_state_mapping(grid, start, all_dir, len_r, len_col):
    st_id, id_st = {}, {}
    ind = 0
    dq = deque()

    for d in range(4):
        dq.append((start[0], start[1], d, 0))
    vis = set()
    while dq:
        state = dq.popleft()
        if state in vis:
            continue
        vis.add(state)
        st_id[state] = ind
        id_st[ind] = state
        ind += 1
        r, c, d, key_avail = state
        if grid[r][c] == "g":
            continue
        for act in range(4):
            if act == 0:
                outcomes = simulate_forward(
                    grid, r, c, d, key_avail, all_dir, len_r, len_col
                )
                for (nr, nc, nd, nkey), _ in outcomes:
                    dq.append((nr, nc, nd, nkey))
            else:
                nd = {1: (d + 3) % 4, 2: (d + 1) % 4, 3: (d + 2) % 4}[act]
                dq.append((r, c, nd, key_avail))
    return st_id, id_st, ind


def generate_transitions(grid, st_id, id_st, all_dir, len_r, len_col):
    trans = []
    for state_idx in range(len(id_st)):
        r, c, d, key_avail = id_st[state_idx]
        if grid[r][c] == "g":
            continue
        outcomes = simulate_forward(grid, r, c, d, key_avail, all_dir, len_r, len_col)
        for outcome, prob in outcomes:
            next_idx = st_id.get(outcome)
            if next_idx is not None:
                trans.append((state_idx, 0, next_idx, -1, prob))
        if act_turns := {
            1: [((d + 3) % 4, 0.9), ((d + 2) % 4, 0.1)],
            2: [((d + 1) % 4, 0.9), ((d + 2) % 4, 0.1)],
            3: [((d + 2) % 4, 0.8), ((d + 3) % 4, 0.1), ((d + 1) % 4, 0.1)],
        }:
            for act, turns in act_turns.items():
                for nd, prob in turns:
                    next_state = (r, c, nd, key_avail)
                    next_idx = st_id.get(next_state)
                    if next_idx is not None:
                        trans.append((state_idx, act, next_idx, -1, prob))
    return trans


def output_MDP(trans, id_st, grid, ind):
    print(f"numStates {ind}")
    print("numActions 4")
    for s, a, ns, r, p in trans:
        print(f"transition {s} {a} {ns} {r} {p}")
    print("mdptype episodic")
    end_states = [
        state_idx
        for state_idx in range(ind)
        if grid[id_st[state_idx][0]][id_st[state_idx][1]] == "g"
    ]
    if end_states:
        print("end", " ".join(map(str, end_states)))
    print("discount 0.99")
    with open("state_mapping.txt", "w") as f:
        for st_i, (r, c, d, key_avail) in id_st.items():
            f.write(f"{st_i} {r} {c} {d} {key_avail}\n")


def MDP_enc(grid):
    len_r, len_col = len(grid), len(grid[0])
    start, goal, key, door = elem_fin(grid)
    all_dir = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    st_id, id_st, ind = bfs_state_mapping(grid, start, all_dir, len_r, len_col)
    trans = generate_transitions(grid, st_id, id_st, all_dir, len_r, len_col)
    output_MDP(trans, id_st, grid, ind)


def main():
    args = arg_par()
    grid = grid_read(args.gridworld)
    MDP_enc(grid)


if __name__ == "__main__":
    main()
