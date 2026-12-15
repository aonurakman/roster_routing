import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import argparse
import ast
import json
import logging
import random
import shutil
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from routerl         import TrafficEnvironment
from routerl         import Keychain as kc
from tqdm            import tqdm


from learners        import PPO, MAT, PC3D
from utils           import *
from mode_choice      import create_travelers
from components import ClusteredRoutesLoader
from components.population import set_daily_population
from components.social_connections import generate_social_network
from visualize.deployment import plot_deployment

def main(algorithm="ippo", script_file=__file__):
    parser = add_arguments()
    args = parser.parse_args()
    ALGORITHM = algorithm
    base_dir = os.path.join(repo_root, "results")
    training_folder = os.path.join(base_dir, args.training_run)
    with open(os.path.join(training_folder, "exp_config.json"), encoding="utf-8") as f:
        training_config = json.load(f)
    if args.env_seed is None:
        args.env_seed = training_config["env_seed"]
    if training_config["algorithm"] != ALGORITHM:
        raise ValueError(f"Use deploy/{training_config['algorithm']}.py for this training run.")
    checkpoint_path = Path(model_snapshot_path(training_folder, training_config["training_eps"], "pt"))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Final training checkpoint not found: {checkpoint_path}")

    network = training_config["network"]
    route_set = training_config["route_set"]
    configure(args.env_seed, args.torch_seed)
    declare_setup(args, ALGORITHM, network, route_set, training_config["env_config"])
    device = get_device()
    params = read_parameters(args, training_folder)
    params.pop("humans_adapt_during_pretraining", None)
    params["observations"] = training_config["observation_type"]

    for key, value in params.items():
        globals()[key] = value
        
    if not use_clustered_routes:
        raise NotImplementedError("This script requires clustered routes.")

    phases = [1, human_learning_episodes + 1]
    phase_names = ["Human stabilization", "Deployment"]
    
    records_folder = os.path.join(base_dir, f"{args.training_run}_{args.id}")
    plots_folder = os.path.join(records_folder, "plots")
    mode_choice_save_path = os.path.join(records_folder, "mode_choice/")
    os.makedirs(records_folder, exist_ok=False)
    custom_network_folder = os.path.join(records_folder, "inputs")
    shutil.copytree(os.path.join(training_folder, "inputs"), custom_network_folder)
    for filename in ("env_config.json", "agents.csv", "paths.csv", "routes.csv", "route.rou.xml"):
        shutil.copy2(os.path.join(training_folder, filename), records_folder)
    shutil.copy2(os.path.join(training_folder, "exp_config.json"),
                 os.path.join(records_folder, "training_config.json"))
    os.makedirs(os.path.join(records_folder, "models"))
    copied_checkpoint = Path(records_folder) / "models" / "policy.pt"
    shutil.copy2(checkpoint_path, copied_checkpoint)
    checkpoint_path = copied_checkpoint
    os.makedirs(mode_choice_save_path)

    od_file_path = os.path.join(custom_network_folder, f"od_{network}.txt")
    with open(od_file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    data = ast.literal_eval(content)
    origins = data['origins']
    destinations = data['destinations']

    agents_csv_path = os.path.join(records_folder, "agents.csv")
    num_agents = len(pd.read_csv(agents_csv_path))
    max_start_time = pd.read_csv(agents_csv_path)['start_time'].max()
            
    total_episodes = human_learning_episodes + deployment_eps
            
    action_masks = None
    route_set_dir = os.path.join(custom_network_folder, route_set)
    clustered_loader = ClusteredRoutesLoader(network, route_set_dir=route_set_dir)
    number_of_paths = clustered_loader.get_number_of_paths()
    action_masks = clustered_loader.create_masks(origins, destinations)
    if not action_masks:
        raise ValueError("The clustered route set contains no action masks.")

    for od_pair, mask in action_masks.items():
        mask_array = np.asarray(mask)
        if mask_array.shape != (number_of_paths,):
            raise ValueError(
                f"Action mask for OD pair {od_pair} has shape "
                f"{mask_array.shape}; expected ({number_of_paths},)."
            )
        if not np.isin(mask_array, (0, 1)).all():
            raise ValueError(
                f"Action mask for OD pair {od_pair} must be binary."
            )
        if not mask_array.any():
            raise ValueError(
                f"Action mask for OD pair {od_pair} has no valid actions."
            )

    agent_ods = {
        (int(row.origin), int(row.destination))
        for row in pd.read_csv(
            agents_csv_path,
            usecols=["origin", "destination"],
        ).itertuples()
    }
    missing_ods = sorted(agent_ods.difference(action_masks))
    if missing_ods:
        raise ValueError(
            "Missing action masks for agent OD pairs: "
            + ", ".join(map(str, missing_ods))
        )

    exp_config_path = os.path.join(records_folder, "exp_config.json")
    dump_config = params.copy()
    if args.project is not None:
        dump_config["project"] = args.project
    dump_config["network"] = network
    dump_config["env_seed"] = args.env_seed
    dump_config["torch_seed"] = args.torch_seed
    dump_config["route_set"] = route_set
    dump_config["env_config"] = training_config["env_config"]
    dump_config["task_config"] = args.task_conf
    dump_config["script"] = script_path_for_config(script_file)
    dump_config["algorithm"] = ALGORITHM
    if ALGORITHM == "pc3d":
        dump_config["pc3d_variant"] = training_config["pc3d_variant"]
    dump_config["observation_type"] = observations
    dump_config["training_run"] = args.training_run
    dump_config["checkpoint"] = os.path.relpath(checkpoint_path, records_folder)
    dump_config["checkpoint_sha256"] = sha256(checkpoint_path.read_bytes()).hexdigest()
    dump_config["action_selection"] = args.action_selection
    dump_config["number_of_paths"] = number_of_paths
    dump_config["num_agents"] = num_agents
    dump_config["use_action_masks"] = action_masks is not None
    with open(exp_config_path, 'w', encoding='utf-8') as f:
        json.dump(dump_config, f, indent=4)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "model_config" not in checkpoint or "routing_spec" not in checkpoint:
        raise ValueError("Checkpoint is missing model or routing metadata. Use a new training checkpoint.")
    if checkpoint["routing_spec"] != clustered_loader.routing_spec(records_folder, observations):
        raise ValueError("Checkpoint routes, masks, or observation type differ from deployment.")

    model_config = checkpoint["model_config"]
    model_class = {"ippo": PPO, "mat": MAT, "pc3d": PC3D}[ALGORITHM]
    shared_model = model_class(**model_config, device=device)
    shared_model.policy_net.load_state_dict(checkpoint["models"]["policy_net"])
    shared_model.policy_net.eval()
    shared_model.policy_net.requires_grad_(False)
    shared_model.deterministic = args.action_selection == 'argmax'

    
    # Initialize the environment
    env = TrafficEnvironment(
        seed = args.env_seed,
        create_agents = False,
        create_paths = False,
        action_masks = action_masks,
        save_detectors_info = False,
        agent_parameters = {
            "human_parameters": {
                "model": human_model,
                "alpha": human_alpha,
                "beta": human_beta,
                "beta_randomness": human_beta_randomness,
                "deterministic": human_deterministic,
            },
            "machine_parameters" : {
                "behavior" : av_behavior,
                "observation_type" : observations
            }
        },
        environment_parameters = {
            "save_every" : save_every,
        },
        simulator_parameters = {
            "network_name" : network,
            "custom_network_folder" : custom_network_folder,
            "sumo_type" : "sumo",
            "simulation_timesteps" : max_start_time
        }, 
        plotter_parameters = {
            "phases" : phases,
            "phase_names" : phase_names,
            "smooth_by" : smooth_by,
            "plot_choices" : plot_choices,
            "records_folder" : records_folder,
            "plots_folder" : plots_folder
        },
        path_generation_parameters = {
            "origins" : origins,
            "destinations" : destinations,
            "number_of_paths" : number_of_paths,
            "visualize_paths" : False
        } 
    )

    env.start()
    env.reset()
    if (model_config["state_size"] != env.get_observation_function().OBS_SIZE
            or model_config["action_space_size"] != env.action_space_size):
        env.stop_simulation()
        raise ValueError("Checkpoint observation or action size differs from deployment.")
    print_agent_counts(env)

    ### Human learning phase ###
    pbar = tqdm(total=total_episodes, desc="Human learning")
    for episode in range(human_learning_episodes):
        env.step()
        pbar.update()

    human_by_id = {int(agent.id): agent for agent in env.human_agents}
    warmup_tt = {
        int(trip[kc.AGENT_ID]): float(trip[kc.TRAVEL_TIME])
        for trip in env.last_episode_travel_times
    }
    
    connections = generate_social_network(env.all_agents, 
                                          topology=social_topology, 
                                          mean_degree=mean_degree,
                                          rewiring_prob=rewiring_prob, 
                                          weight_sigma=weight_sigma, 
                                          ensure_connected=ensure_connected, 
                                          seed=args.env_seed
                                          )
    mode_choice_model = create_travelers(env.all_agents, warmup_tt, connections, params, args.env_seed)
        
    mode_choice_stats = list()
    for agent in env.all_agents:
        mode_choice_stats.append(mode_choice_model[int(agent.id)].get_state(mode="full"))
    df = pd.DataFrame(mode_choice_stats)
    df.to_csv(os.path.join(mode_choice_save_path, f"mode_initial.csv"), index=False)
    
    ### Deployment phase ###
    env.human_learning = True
    pbar.set_description("AV deployment")
    os.makedirs(plots_folder, exist_ok=True)
    for episode in range(deployment_eps):
        # Mode choice
        av_ids = {agent_id for agent_id in human_by_id if mode_choice_model[agent_id].choose()}
        set_daily_population(env, human_by_id, av_ids)
        reset_observations, _ = env.reset()
        if ALGORITHM == "mat":
            shared_model.start_day(reset_observations, env.possible_agents)
                
        save_mode_choice = (env.day + 1) % env.save_every == 0
        if save_mode_choice:
            mode_choice_stats = list()
            for agent in env.all_agents:
                state = mode_choice_model[int(agent.id)].get_state(mode="short")
                state["cost_h"], state["cost_av"] = state.pop("cost")
                mode_choice_stats.append(state)
            
        if not env.machine_agents:
            env.step()

        for agent_id in env.agent_iter():
            observation, _, termination, truncation, _ = env.last()
            
            action = None
            if not (termination or truncation):
                agent = human_by_id[int(agent_id)]
                mask = action_masks[(agent.origin, agent.destination)]
                action = shared_model.act(observation, agent_id, mask=mask, record=False)
                
            env.step(action)

        if save_mode_choice:
            df = pd.DataFrame(mode_choice_stats)
            df.to_csv(os.path.join(mode_choice_save_path, f"mode_{env.day}.csv"), index=False, float_format="%.3f")

        tt_by_id = {
            int(trip[kc.AGENT_ID]): float(trip[kc.TRAVEL_TIME])
            for trip in env.last_episode_travel_times
        }
        for agent_id, traveler in mode_choice_model.items():
            traveler.learn(tt_by_id[agent_id])

        wom = {agent_id: traveler.emit_wom() for agent_id, traveler in mode_choice_model.items()}
        for traveler in mode_choice_model.values():
            traveler.digest_wom(wom)
            
        pbar.update()
    
    # Finalize the experiment
    pbar.close()

    env.stop_simulation()
    clear_SUMO_files(os.path.join(records_folder, "SUMO_output"), os.path.join(records_folder, "episodes"), remove_additional_files=True)
    plot_deployment([records_folder])
    if not args.skip_metrics:
        run_metrics_analysis(records_folder)


if __name__ == "__main__":
    main()
