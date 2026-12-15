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

import numpy as np
import pandas as pd
import torch

from routerl         import TrafficEnvironment
from routerl         import Keychain as kc
from tqdm            import tqdm
from numpy.random    import normal


from learners        import PPO, MAT, PC3D
from utils           import *
from mode_choice      import Traveler
from components import ClusteredRoutesLoader, resolve_route_set
from components.population import set_daily_population
from components.social_connections import generate_social_network

def main(algorithm="ippo", script_file=__file__):
    parser = add_arguments()
    args = parser.parse_args()
    ALGORITHM = algorithm
    configure(args.env_seed, args.torch_seed)
    declare_setup(args, ALGORITHM)
    device = get_device()
    params = read_parameters(args, ALGORITHM)
    params.pop("deployment_eps", None)

    for key, value in params.items():
        globals()[key] = value
        
    if not use_clustered_routes:
        raise NotImplementedError("This script requires clustered routes.")
    route_set = resolve_route_set(args.net, args.route_set)
    print(f"Route set: {route_set}")

    source_network_folder = os.path.join(repo_root, "networks", args.net)
    phases = [1, human_learning_episodes + 1]
    phase_names = ["Human stabilization", "AV training"]
    
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results")
    records_folder = os.path.join(base_dir, args.id)
    plots_folder = os.path.join(records_folder, "plots")
    os.makedirs(records_folder, exist_ok=False)
    custom_network_folder = os.path.join(records_folder, "inputs")
    os.makedirs(custom_network_folder)
    for filename in (f"{args.net}.net.xml", f"od_{args.net}.txt"):
        shutil.copy2(os.path.join(source_network_folder, filename), custom_network_folder)
    shutil.copytree(os.path.join(source_network_folder, "clustered_routes", route_set),
                    os.path.join(custom_network_folder, route_set))
    shutil.copy2(os.path.join(repo_root, "config", "env_config", f"{args.env_conf}.json"),
                 os.path.join(records_folder, "env_config.json"))

    od_file_path = os.path.join(custom_network_folder, f"od_{args.net}.txt")
    with open(od_file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    data = ast.literal_eval(content)
    origins = data['origins']
    destinations = data['destinations']

    # Copy agents.csv from custom_network_folder to records_folder
    agents_csv_path = os.path.join(source_network_folder, "agents.csv")
    num_agents = len(pd.read_csv(agents_csv_path))
    if os.path.exists(agents_csv_path):
        new_agents_csv_path = os.path.join(records_folder, "agents.csv")
        with open(agents_csv_path, 'r', encoding='utf-8') as f:
            content = f.read()
        with open(new_agents_csv_path, 'w', encoding='utf-8') as f:
            f.write(content)
        max_start_time = pd.read_csv(new_agents_csv_path)['start_time'].max()
    else:
        raise FileNotFoundError(f"Agents CSV file not found at {agents_csv_path}. Please check the network folder.")
            
    total_episodes = human_learning_episodes + training_eps
            
    action_masks = None
    route_set_dir = os.path.join(custom_network_folder, route_set)
    clustered_loader = ClusteredRoutesLoader(args.net, route_set_dir=route_set_dir)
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
    dump_config["network"] = args.net
    dump_config["env_seed"] = args.env_seed
    dump_config["torch_seed"] = args.torch_seed
    dump_config["route_set"] = route_set
    dump_config["env_config"] = args.env_conf
    dump_config["task_config"] = args.task_conf
    dump_config["alg_config"] = args.alg_conf
    dump_config["script"] = script_path_for_config(script_file)
    dump_config["algorithm"] = ALGORITHM
    if ALGORITHM == "pc3d":
        dump_config["pc3d_variant"] = "one_step"
    dump_config["observation_type"] = observations
    dump_config["number_of_paths"] = number_of_paths
    dump_config["num_agents"] = num_agents
    dump_config["use_action_masks"] = action_masks is not None
    with open(exp_config_path, 'w', encoding='utf-8') as f:
        json.dump(dump_config, f, indent=4)

    clustered_loader.export_paths_routes(records_folder, origins, destinations)

    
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
            "network_name" : args.net,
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
    print_agent_counts(env)

    ### Human learning phase ###
    pbar = tqdm(total=total_episodes, desc="Human learning")
    for episode in range(human_learning_episodes):
        env.step()
        pbar.update()

    human_by_id = {int(agent.id): agent for agent in env.human_agents}
    traveler_ids = list(human_by_id)
    
    model_config = dict(
        state_size=env.get_observation_function().OBS_SIZE,
        action_space_size=env.action_space_size,
        batch_size=batch_size, lr=lr, num_epochs=num_epochs,
        clip_eps=clip_eps, normalize_advantage=normalize_advantage, entropy_coef=entropy_coef,
    )
    if ALGORITHM == "mat":
        model_config.update(n_embd=n_embd, n_head=n_head, n_block=n_block,
                            value_loss_coef=value_loss_coef, max_grad_norm=max_grad_norm)
        shared_model = MAT(**model_config, device=device)
    elif ALGORITHM == "pc3d":
        model_config.update(num_hidden=num_hidden, widths=widths, set_embed_dim=set_embed_dim,
                            num_tokens=num_tokens, value_loss_coef=value_loss_coef,
                            distill_weight=distill_weight, teacher_ema_tau=teacher_ema_tau,
                            ctx_reliance_min=ctx_reliance_min, ctx_reliance_max=ctx_reliance_max,
                            max_grad_norm=max_grad_norm)
        shared_model = PC3D(**model_config, device=device)
    else:
        model_config.update(value_lr=value_lr, num_hidden=num_hidden, widths=widths)
        shared_model = PPO(**model_config, device=device)
    routing_spec = clustered_loader.routing_spec(records_folder, observations)
    
    ### Learning phase ###
    env.human_learning = humans_adapt_during_pretraining
    pbar.set_description("AV learning")
    os.makedirs(plots_folder, exist_ok=True)

    seed_rng = random.Random(args.env_seed)
    fleet_rng = random.Random(seed_rng.getrandbits(64))
    batch_rng = random.Random(seed_rng.getrandbits(64))

    fleet_step = min(granularity, len(traveler_ids))
    for episode in range(training_eps):
        num_agents_to_switch = fleet_rng.randint(fleet_step, len(traveler_ids))
        num_agents_to_switch = (num_agents_to_switch // fleet_step) * fleet_step
        av_ids = set(fleet_rng.sample(traveler_ids, num_agents_to_switch))
        set_daily_population(env, human_by_id, av_ids)
        reset_observations, _ = env.reset()
        if ALGORITHM in ("mat", "pc3d"):
            shared_model.start_day(reset_observations, env.possible_agents)

        for agent_id in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            
            action = None
            if not (termination or truncation):
                agent = human_by_id[int(agent_id)]
                mask = action_masks[(agent.origin, agent.destination)]
                action = shared_model.act(observation, agent_id, mask=mask)
            else:
                shared_model.push(agent_id, reward)
                action = None
                
            env.step(action)

        assert not shared_model.pending, "Some AV actions did not receive rewards"
            
        completed_days = episode + 1
        if completed_days % update_every == 0 or completed_days == training_eps:
            shared_model.learn(batch_rng)
            
        if episode % plot_every == 0:
            env.plot_results()
            
        if completed_days == training_eps or should_save_model_snapshot(completed_days, training_eps, args.save_model_every):
            models = {"policy_net": shared_model.policy_net.state_dict()}
            if ALGORITHM in ("ippo", "pc3d"):
                models["value_net"] = shared_model.value_net.state_dict()
            if ALGORITHM == "pc3d":
                models["target_teacher"] = shared_model.target_teacher.state_dict()
            torch.save(
                {
                    "algorithm": ALGORITHM,
                    "training_episode": completed_days,
                    "model_config": model_config,
                    "routing_spec": routing_spec,
                    "models": models,
                },
                model_snapshot_path(records_folder, completed_days, "pt"),
            )
        pbar.update()
    
    # Finalize the experiment
    pbar.close()
    env.plot_results()

    loss_records = [
        {"iteration": iteration, "loss": loss}
        for iteration, loss in enumerate(shared_model.loss, start=1)
    ]
    loss_columns = ["iteration", "loss"]
    if ALGORITHM == "pc3d":
        for record, diagnostics in zip(loss_records, shared_model.diagnostics):
            record.update(diagnostics)
        loss_columns += ["policy_loss", "value_loss", "distill_loss", "distill_mse", "gate"]
    save_loss_records(records_folder, loss_records, columns=loss_columns)

    env.stop_simulation()
    clear_SUMO_files(os.path.join(records_folder, "SUMO_output"), os.path.join(records_folder, "episodes"), remove_additional_files=True)
    if not args.skip_metrics:
        run_metrics_analysis(records_folder)


if __name__ == "__main__":
    main()
