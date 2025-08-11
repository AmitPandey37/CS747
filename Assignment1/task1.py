"""
NOTE: You are only allowed to edit this file between the lines that say:
    # START EDITING HERE
    # END EDITING HERE

This file contains the base Algorithm class that all algorithms should inherit
from. Here are the method details:
    - __init__(self, num_arms, horizon): This method is called when the class
        is instantiated. Here, you can add any other member variables that you
        need in your algorithm.
    
    - give_pull(self): This method is called when the algorithm needs to
        select an arm to pull. The method should return the index of the arm
        that it wants to pull (0-indexed).
    
    - get_reward(self, arm_index, reward): This method is called just after the 
        give_pull method. The method should update the algorithm's internal
        state based on the arm that was pulled and the reward that was received.
        (The value of arm_index is the same as the one returned by give_pull.)

We have implemented the epsilon-greedy algorithm for you. You can use it as a
reference for implementing your own algorithms.
"""

import numpy as np
import math


class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon

    def give_pull(self):
        raise NotImplementedError

    def get_reward(self, arm_index, reward):
        raise NotImplementedError


# Example implementation of Epsilon Greedy algorithm
class Eps_Greedy(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        self.eps = 0.1
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)

    def give_pull(self):
        if np.random.rand() < self.eps:
            return np.random.randint(self.num_arms)  # Random exploration
        else:
            return np.argmax(self.values)  # Exploit best known arm

    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value


# START EDITING HERE
# END EDITING HERE


class UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
        self.ucb = np.full(num_arms, float("inf"))
        self.t = 0

    def give_pull(self):
        if self.t > self.horizon:
            raise StopIteration("Exceeded Horizon")

        if 0 in self.counts:
            return np.argmin(self.counts)  # Pull each arm once before using UCB formula
        else:
            return np.argmax(self.ucb)  # Select the arm with the highest UCB value

    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value
        self.t += 1
        self.ucb = self.values + np.sqrt(2 * math.log(self.t) / (self.counts + 1e-5))


class KL_UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # START EDITING HERE
        # END EDITING HERE
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
        self.klucb = np.full(num_arms, float("inf"))
        self.t = 1
        self.num_arms = num_arms

    def give_pull(self):
        # START EDITING HERE
        if self.t > self.horizon:
            raise StopIteration("Exceeded Horizon")
        if 0 in self.counts:
            return np.argmin(self.counts)

        return np.argmax(self.klucb)
        # END EDITING HERE

    def findq(self, p, u, t):
        start = p
        end = 1
        ans = (math.log(t) + 3 * math.log(math.log(t))) / (u + 1e-9)
        while abs(start - end) > 1e-2:
            q = (start + end) / 2

            kl = p * math.log((p * 1000) / (q * 1000) + 1e-15) + (1 - p) * math.log(
                ((1 - p) * 1000) / ((1 - q) * 1000) + 1e-15
            )
            if kl > ans:
                end = q
            elif kl < ans:
                start = q
            else:
                return q

        return (start + end) / 2

    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value
        self.t += 1
        if self.t > self.num_arms:
            for i in range(self.num_arms):
                self.klucb[i] = self.findq(self.values[i], self.counts[i], self.t)
        # END EDITING HERE


class Thompson_Sampling(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # START EDITING HERE
        self.alpha = np.zeros(num_arms)
        self.beta = np.zeros(num_arms)
        # END EDITING HERE

    def give_pull(self):
        # START EDITING HERE
        ans = np.zeros(self.num_arms)
        for i in range(self.num_arms):
            ans[i] = np.random.beta(self.alpha[i] + 1, self.beta[i] + 1)
        return np.argmax(ans)
        # END EDITING HERE

    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        if reward == 1:
            self.alpha[arm_index] += 1
        else:
            self.beta[arm_index] += 1
        # END EDITING HERE
