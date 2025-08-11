import os
import sys
import argparse
import numpy as np
from pulp import *
import pulp
import random


class MDP:
    def __init__(self, input_file):
        self.num_states = 0
        self.num_actions = 0
        self.mdp_type = None
        self.discount = 1.0
        self.trans = {}
        self.end_states = []
        self.mdp_path = input_file
        self.state_vals = None
        self.Q_map = None

    def build_mtrx(self):
        self.state_vals = np.zeros(self.num_states)
        self.Q_map = np.zeros((self.num_states, self.num_actions))

    def rec_trans(self, _tok_):
        s = int(float(_tok_[1]))
        act = int(float(_tok_[2]))
        s_next = int(float(_tok_[3]))
        r = float(_tok_[4])
        p = float(_tok_[5])
        if (s, act) not in self.trans:
            self.trans[(s, act)] = []
        self.trans[(s, act)].append((s_next, r, p))

    def pol_eval(self, pol_file):
        pol_list = []
        with open(pol_file, "r") as f:
            for l in f:
                _tok_ = l.strip().split()
                if not _tok_:
                    continue
                elif len(_tok_) >= 2:
                    pol_list.append(int(float(_tok_[1])))
                else:
                    pol_list.append(int(float(_tok_[0])))
        pol = np.array(pol_list, dtype=int)
        rtol = 0
        atol = 1e-6
        while True:
            new_vals = np.zeros(self.num_states)
            for s in range(self.num_states):
                act = pol[s]
                q_sa = 0.0
                if (s, act) in self.trans:
                    for s_next, r, p in self.trans[(s, act)]:
                        q_sa += p * (r + self.discount * self.state_vals[s_next])
                new_vals[s] = q_sa
                self.Q_map[s, act] = q_sa
            if np.allclose(new_vals, self.state_vals, rtol=rtol, atol=atol):
                break
            self.state_vals = new_vals.copy()
        for s in range(self.num_states):
            best_act = int(np.argmax(self.Q_map[s]))
            print(f"{self.state_vals[s]:.6f} {best_act}")

    def lp_solve(self):
        gamma = self.discount
        lp_prob = LpProblem("MDP", LpMinimize)
        st_names = [str(i) for i in range(self.num_states)]
        V_vars = LpVariable.dicts("V", st_names, lowBound=None, cat="Continuous")
        lp_prob += lpSum([V_vars[n] for n in st_names]), "Objective"
        for s in self.end_states:
            lp_prob += V_vars[str(s)] == 0, f"Terminal_{s}"
        for s in range(self.num_states):
            if s in self.end_states:
                continue
            for act in range(self.num_actions):
                if (s, act) in self.trans:
                    expr = lpSum(
                        [
                            p * (r + gamma * V_vars[str(s_next)])
                            for (s_next, r, p) in self.trans[(s, act)]
                        ]
                    )
                    lp_prob += V_vars[str(s)] >= expr, f"Constraint_{s}_{act}"
        lp_prob.solve(PULP_CBC_CMD(msg=0))
        self.state_vals = np.array(
            [float(V_vars[str(i)].varValue) for i in range(self.num_states)]
        )
        for s in range(self.num_states):
            for act in range(self.num_actions):
                total = 0.0
                if (s, act) in self.trans:
                    for s_next, r, p in self.trans[(s, act)]:
                        total += p * (r + gamma * self.state_vals[s_next])
                self.Q_map[s, act] = total
        for s in range(self.num_states):
            best_act = int(np.argmax(self.Q_map[s]))
            print(f"{self.state_vals[s]:.6f} {best_act}")

    def policy_iter(self):
        tol_abs = 1e-11
        Pi = np.zeros(self.num_states, dtype=int)
        while True:
            # Policy Evaluation
            self.state_vals.fill(0)
            while True:
                new_vals = np.zeros(self.num_states)
                for s in range(self.num_states):
                    trans = self.trans.get((s, Pi[s]))
                    if trans:
                        new_vals[s] = sum(
                            p * (r + self.discount * self.state_vals[s_next])
                            for s_next, r, p in trans
                        )
                if np.max(np.abs(new_vals - self.state_vals)) < tol_abs:
                    break
                self.state_vals[:] = new_vals

            # Policy Improvement
            policy_stable = True
            for s in range(self.num_states):
                q_vals = np.zeros(self.num_actions)
                for act in range(self.num_actions):
                    trans = self.trans.get((s, act))
                    if trans:
                        q_vals[act] = sum(
                            p * (r + self.discount * self.state_vals[s_next])
                            for s_next, r, p in trans
                        )
                if q_vals.max() > self.state_vals[s] + 1e-9:
                    policy_stable = False
                    improving_actions = np.where(q_vals > self.state_vals[s] + 1e-9)[0]
                    Pi[s] = random.choice(improving_actions.tolist())
            if policy_stable:
                break
        for s in range(self.num_states):
            q_vals = np.zeros(self.num_actions)
            for act in range(self.num_actions):
                trans = self.trans.get((s, act))
                if trans:
                    q_vals[act] = sum(
                        p * (r + self.discount * self.state_vals[s_next])
                        for s_next, r, p in trans
                    )
            self.Q_map[s, :] = q_vals
            best_act = int(np.argmax(q_vals))
            print(f"{self.state_vals[s]:.6f} {best_act}")

    def input_parse(self):
        with open(self.mdp_path, "r") as f:
            lines = f.readlines()
        for l in lines:
            l = l.strip()
            if not l:
                continue
            _tok_ = l.split()
            header = _tok_[0]
            if header == "numStates":
                self.num_states = int(_tok_[1])
            elif header == "numActions":
                self.num_actions = int(_tok_[1])
                self.build_mtrx()
            elif header == "transition":
                self.rec_trans(_tok_)
            elif header == "mdptype":
                self.mdp_type = _tok_[1]
            elif header == "end":
                if int(_tok_[1]) != -1:
                    for _tok_item_ in _tok_[1:]:
                        self.end_states.append(int(_tok_item_))
            elif header == "discount":
                self.discount = float(_tok_[1])


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--mdp", type=str, required=True, help="Path to the MDP file"
    )
    arg_parser.add_argument(
        "--algorithm",
        type=str,
        required=False,
        default="hpi",
        help="Algorithm to use: hpi, lp, or default (hpi)",
    )
    arg_parser.add_argument(
        "--policy",
        type=str,
        required=False,
        help="Path to the policy file (if evaluating a given policy)",
    )
    args = arg_parser.parse_args()
    mdp_solver = MDP(args.mdp)
    mdp_solver.input_parse()
    if args.policy:
        mdp_solver.pol_eval(args.policy)
    elif args.algorithm == "hpi":
        mdp_solver.lp_solve()
    else:
        mdp_solver.policy_iter()
