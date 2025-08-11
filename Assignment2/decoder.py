import argparse
import numpy as np


def arg_par():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mdp", required=True, help="Path to MDP file")
    parser.add_argument(
        "--value-policy", required=True, help="Path to value-policy file"
    )
    parser.add_argument(
        "--gridworld", required=True, help="Path to test gridworld file"
    )
    return parser.parse_args()


def state_map_read(file_path="state_mapping.txt"):
    mppin = {}
    with open(file_path, "r") as f:
        for l in f:
            _tok_ = l.strip().split()
            if len(_tok_) < 5:
                continue
            indx = int(_tok_[0])
            state = (int(_tok_[1]), int(_tok_[2]), int(_tok_[3]), int(_tok_[4]))
            mppin[state] = indx
    return mppin


def pol_read(file_path):
    pol = []
    with open(file_path, "r") as f:
        for l in f:
            _tok_ = l.strip().split()
            if len(_tok_) >= 2:
                pol.append(int(_tok_[1]))
    return pol


def case_test_read(file_path):
    case_test = []
    with open(file_path, "r") as f:
        lines = f.readlines()

    grid_curr = []
    i = 0
    while i < len(lines):
        l = lines[i].strip()
        if l.startswith("Testcase"):
            if grid_curr:
                case_test.append(grid_curr)
                grid_curr = []
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            while i < len(lines) and not lines[i].strip().startswith("Testcase"):
                if lines[i].strip():
                    grid_curr.append(lines[i].strip().split())
                i += 1
        else:
            i += 1
    if grid_curr:
        case_test.append(grid_curr)

    return case_test


def agent_find(grid):
    for i, row in enumerate(grid):
        for j, cell in enumerate(row):
            if cell in [">", "<", "^", "v"]:
                dir_map = {">": 0, "v": 1, "<": 2, "^": 3}
                return i, j, dir_map[cell]
    return None


def key_exists_check(grid):
    for row in grid:
        if "k" in row:
            return True
    return False


def main():
    args = arg_par()
    mppin = state_map_read()
    pol = pol_read(args.value_policy)
    case_test = case_test_read(args.gridworld)

    _acts_ = []
    for grid in case_test:
        pos_ag = agent_find(grid)
        if pos_ag:
            r, c, d = pos_ag
            key_avail = 0 if key_exists_check(grid) else 1
            state_key = (r, c, d, key_avail)
            indx = mppin.get(state_key, None)
            _acts_.append(pol[indx] if indx is not None else 0)
        else:
            _acts_.append(0)
    print(" ".join(map(str, _acts_)))


if __name__ == "__main__":
    main()
