"""
NOTE: You are only allowed to edit this file between the lines that say:
    # START EDITING HERE
    # END EDITING HERE

This file contains the CostlySetBanditsAlgo class. Here are the method details:
    - __init__(self, num_arms, horizon, fault): This method is called when the class
        is instantiated. Here, you can add any other member variables that you
        need in your algorithm.
    
    - give_query_set(self): This method is called when the algorithm needs to
        provide a query set to the oracle. The method should return an array of 
        arm indices that specifies the query set.
    
    - get_reward(self, arm_index, reward): This method is called just after the 
        give_query_set method. The method should update the algorithm's internal
        state based on the arm that was pulled and the reward that was received.
"""

import numpy as np
from task1 import Algorithm

# START EDITING HERE
# You can use this space to define any helper functions that you need
# END EDITING HERE


class CostlySetBanditsAlgo(Algorithm):
    def __init__(self, num_arms, horizon):
        # You can add any other variables you need here
        self.num_arms = num_arms
        self.horizon = horizon
        # START EDITING HERE
        self.alpha = np.ones(num_arms)
        self.beta = np.ones(num_arms)

        # END EDITING HERE

    def give_query_set(self):
        # START EDITING HERE
        ans = np.zeros(self.num_arms)
        for i in range(self.num_arms):
            ans[i] = np.random.beta(self.alpha[i] + 1, self.beta[i] + 1)
        sorted_arm_samples = np.argsort(-ans)
        curr_best_reward = 0
        best_net_reward = 0
        top_k = 1
        for i in range(1, len(sorted_arm_samples)):
            curr_best_reward += ans[sorted_arm_samples[i - 1]]
            exp_net_reward = (curr_best_reward / i) - (1.0 / i)
            if exp_net_reward >= best_net_reward:
                best_net_reward = exp_net_reward
                top_k = i
        return sorted_arm_samples[:top_k]

        # END EDITING HERE

    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        if reward == 1:
            self.alpha[arm_index] += 1
        else:
            self.beta[arm_index] += 1
        # END EDITING HERE
