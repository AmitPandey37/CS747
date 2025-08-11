import highway_env
import gymnasium
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import cma
from cma.optimization_tools import EvalParallel2
import argparse
import warnings
import math
import os
import time

warnings.filterwarnings("ignore")

env = gymnasium.make("racetrack-v0", render_mode="rgb_array")
previous_error = None
integral_error = 0.0


def policy(state, info, eval_mode=False, params=[]):
    global previous_error, integral_error
    if eval_mode:
        if os.path.exists("cmaes_params.json"):
            param_df = pd.read_json("cmaes_params.json")
            params = np.array(param_df.iloc[0]["Params"])
        else:
            print("Warning: cmaes_params.json not found. Using default PID parameters.")
            params = []
    if len(params) >= 3:
        kp, ki, kd = params[:3]
    else:
        kp, ki, kd = 3.0, 0.1, 0.05
    car_row, car_col = 12, 6
    lamda = 0.2
    convex_combination = [lamda**i for i in range(13)]
    total = sum(convex_combination)
    convex_combination = [i / total for i in convex_combination]
    x_desired = 0
    for i in range(13):
        l_most = -1
        r_most = -1
        for j in range(13):
            if state[i][j] == 1:
                if l_most == -1:
                    l_most = j
                else:
                    r_most = j
        if l_most == -1 or r_most == -1:
            mid = car_col
        else:
            mid = (l_most + r_most) / 2.0
        x_desired += convex_combination[12 - i] * mid
    angle = math.atan2((x_desired - 6), 13)
    steering = 6 * angle
    v_des = 9.15
    v_current = info.get("speed", 0)
    error = v_des - v_current
    if previous_error is None:
        previous_error = error
    derivative = error - previous_error
    integral_error += error
    acceleration = kp * error + ki * integral_error + kd * derivative
    previous_error = error
    return [acceleration, steering]


def fitness(params):
    global previous_error, integral_error
    env_local = gymnasium.make("racetrack-v0", render_mode="rgb_array")
    num_tracks = 6
    total_distance = 0.0
    seeds = [2025, 42, 123]
    for seed in seeds:
        for t in range(num_tracks):
            previous_error = None
            integral_error = 0.0
            env_local.unwrapped.config["track"] = t
            (obs, info) = env_local.reset(seed=seed)
            state = obs[0]
            done = False
            while not done:
                action = policy(state, info, eval_mode=False, params=params)
                (obs, _, term, trunc, info) = env_local.step(action)
                state = obs[0]
                done = term or trunc
            distance = info.get("distance_covered", 0)
            total_distance += distance
    env_local.close()
    average_distance = total_distance / (len(seeds) * num_tracks)
    return -average_distance


def call_cma(num_gen=50, pop_size=8, num_policy_params=3):
    sigma0 = 0.5
    x0 = np.array([3.0, 0.1, 0.05])
    opts = {"maxiter": num_gen, "popsize": pop_size, "verb_disp": 1, "seed": 2025}
    es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
    with EvalParallel2(fitness, es.popsize + 1) as eval_all:
        while not es.stop():
            X = es.ask()
            fitness_vals = eval_all(X)
            es.tell(X, fitness_vals)
            es.logger.add()
            es.disp()
    es.result_pretty()
    return es.result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train", action="store_true", help="Train with CMA-ES optimization"
    )
    parser.add_argument("--eval", action="store_true", help="Evaluate the policy")
    parser.add_argument(
        "--numTracks", type=int, default=6, help="Number of tracks for evaluation"
    )
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument(
        "--render", action="store_true", help="Record video of evaluation"
    )
    args = parser.parse_args()
    train_mode = args.train
    eval_mode = args.eval
    num_tracks = args.numTracks
    seed = args.seed
    rendering = args.render
    if train_mode:
        print("Starting CMA-ES training for PID parameters...")
        start_time = time.time()
        result = call_cma(num_gen=50, pop_size=8, num_policy_params=3)
        end_time = time.time()
        print(f"Training completed in {end_time - start_time:.2f} seconds")
        best_params = result[0]
        print("Best PID parameters found:", best_params)
        best_params_df = pd.DataFrame({"Params": [best_params.tolist()]})
        best_params_df.to_json("cmaes_params.json")
    if rendering:
        from gymnasium.wrappers import RecordVideo

        env = RecordVideo(
            env,
            video_folder="videos",
            name_prefix="eval",
            episode_trigger=lambda x: True,
        )
    if not train_mode:
        track_score_list = []
        for t in range(num_tracks):
            env.unwrapped.config["track"] = t
            (obs, info) = env.reset(seed=seed)
            state = obs[0]
            done = False
            while not done:
                action = policy(state, info, eval_mode=True)
                (obs, _, term, trunc, info) = env.step(action)
                state = obs[0]
                done = term or trunc
            track_score = np.round(info.get("distance_covered", 0), 4).item()
            print("Track " + str(t) + " score:", track_score)
            track_score_list.append(track_score)
        env.close()
        perf_df = pd.DataFrame()
        perf_df["Track_number"] = [n for n in range(num_tracks)]
        perf_df["Score"] = track_score_list
        perf_df.to_json("Performance_" + str(seed) + ".json")
        plt.scatter(np.arange(len(track_score_list)), track_score_list)
        plt.xlabel("Track index")
        plt.ylabel("Scores")
        plt.title("Scores across various tracks")
        plt.savefig("Evaluation.jpg")
        plt.close()
    if train_mode:
        datContent = [i.strip().split() for i in open("outcmaes/fit.dat").readlines()]
        generations = []
        evaluations = []
        bestever = []
        best = []
        median = []
        worst = []
        for i in range(1, len(datContent)):
            generations.append(int(datContent[i][0]))
            evaluations.append(int(datContent[i][1]))
            bestever.append(-float(datContent[i][4]))
            best.append(-float(datContent[i][5]))
            median.append(-float(datContent[i][6]))
            worst.append(-float(datContent[i][7]))
        logs_df = pd.DataFrame()
        logs_df["Generations"] = generations
        logs_df["Evaluations"] = evaluations
        logs_df["BestEver"] = bestever
        logs_df["Best"] = best
        logs_df["Median"] = median
        logs_df["Worst"] = worst
        logs_df.to_csv("logs.csv")
        plt.plot(generations, best, color="green")
        plt.plot(generations, median, color="blue")
        plt.xlabel("Number of generations")
        plt.ylabel("Fitness")
        plt.legend(["Best", "Median"])
        plt.title("Evolution of fitness across generations")
        plt.savefig("LearningCurve.jpg")
        plt.close()
