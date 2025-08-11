# Task 3
# Using inspiration from code in task1.py and simulator.py write the appropriate functions to create the plot required.

import numpy as np
import matplotlib.pyplot as plt
from bernoulli_bandit import *
from task1 import Algorithm
from multiprocessing import Pool


# DEFINE your algorithm class here
class EpsilonGreedy(Algorithm):
    def __init__(self, num_arms, horizon, eps):
        super().__init__(num_arms, horizon)
        self.eps = eps
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
        self.total_reward = 0

    def give_pull(self):
        if np.random.random() < self.eps:
            return np.random.randint(self.num_arms)
        else:
            return np.argmax(self.values)

    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value
        self.total_reward += reward

    def run(self, bandit):
        for i in range(self.num_arms):
            reward = bandit.pull(i)
            self.get_reward(i, reward)
        for t in range(self.num_arms, self.horizon):
            arm = self.give_pull()
            reward = bandit.pull(arm)
            self.get_reward(arm, reward)
        return self.total_reward


# DEFINE single_sim_task3() HERE
def single_sim_task3(eps, seed=None):
    if seed is not None:
        np.random.seed(seed)

    mean_arm_rewards = [0.7, 0.6, 0.5, 0.4, 0.3]
    horizon = 30000
    bandit = BernoulliBandit(mean_arm_rewards)
    agent_bandit = EpsilonGreedy(
        num_arms=len(mean_arm_rewards), horizon=horizon, eps=eps
    )
    obtained_reward = agent_bandit.run(bandit)

    optimal_val = max(mean_arm_rewards) * horizon
    regret = optimal_val - obtained_reward
    return regret


# DEFINE simulate_task3() HERE
def simulate_task3(eps, num_sims=50):
    regrets = []
    for i in range(num_sims):
        regrets.append(single_sim_task3(eps, seed=i))
    return np.mean(regrets)


# DEFINE task3() HERE
def task3():
    epsilons = np.arange(0, 1.01, 0.01)
    avg_reg = []

    for eps in epsilons:
        avg_reg.append(simulate_task3(eps, num_sims=50))

    avg_regrets = np.array(avg_reg)
    best_val_index = np.argmin(avg_regrets)
    best_epsilon = epsilons[best_val_index]
    print(f"Epsilon value for Lowest Regret = {best_epsilon:.2f}")

    plt.figure(figsize=(10, 6))
    plt.plot(epsilons, avg_regrets, linestyle="-")
    plt.xlabel("Epsilon")
    plt.ylabel("Avg Regret")
    plt.title("Avg Regret vs. Epsilon")
    plt.savefig("task3.png")


# Call task3() to generate the plots
if __name__ == "__main__":
    task3()
