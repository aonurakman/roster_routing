from numpy.random import normal

from .gawron import Traveler as Gawron
from .momas import Traveler as MoMaS


def create_travelers(agents, travel_times, connections, params, seed) -> dict:
    model = params["mode_choice_model"]
    if model == "gawron":
        traveler_class = Gawron
        sampled_parameters = ["pref_av", "wom_coef", "inertia", "tau", "av_bias"]
    elif model == "momas":
        traveler_class = MoMaS
        sampled_parameters = ["pref_av", "tau"]
    else:
        raise ValueError("Unrecognized mode choice model: " + model)

    samples = {
        name: normal(params[f"{name}_mean"], params[f"{name}_std"], len(agents))
        for name in sampled_parameters
    }
    travelers = dict()
    for idx, agent in enumerate(agents):
        agent_id = int(agent.id)
        initial_tt_h = travel_times[agent_id]
        parameters = {
            "pref_av": samples["pref_av"][idx],
            "alpha": params["mc_alpha"],
            "tau": samples["tau"][idx],
            "initial_tt_h": initial_tt_h,
            "seed": seed,
        }
        if model == "gawron":
            parameters.update(
                wom_coef=samples["wom_coef"][idx],
                inertia=samples["inertia"][idx],
                initial_tt_av=initial_tt_h + samples["av_bias"][idx],
            )
        else:
            parameters.update(
                wom_weight=params["wom_weight"],
                initial_experience=params["initial_experience"],
                initial_wom=params["initial_wom"],
                opinion_learning_rate=params["opinion_learning_rate"],
            )
        travelers[agent_id] = traveler_class(agent_id, connections[agent_id], **parameters)
    return travelers
