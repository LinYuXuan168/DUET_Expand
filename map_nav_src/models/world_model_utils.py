import torch
import torch.nn.functional as F


def first_prediction_for_decision(predicted_states):
    """Return a detached K1 state for the final navigation decision."""
    if predicted_states.dim() != 3 or predicted_states.size(1) < 1:
        raise ValueError(
            'predicted_states must have shape [batch, horizon, state_dim]'
        )
    return predicted_states[:, :1].detach()


def select_future_viewpoints(
    shortest_paths,
    scan,
    pre_action_vpid,
    goal_vpid,
    ended,
    pred_horizon,
):
    """Select K1..K future targets, with K1 equal to the preselected node."""
    if pred_horizon < 1:
        raise ValueError('pred_horizon must be >= 1')
    if ended or pre_action_vpid is None:
        return []

    try:
        path = shortest_paths[scan][pre_action_vpid][goal_vpid]
    except KeyError as exc:
        raise RuntimeError(
            'No path from preselected viewpoint %s to goal %s in scan %s' % (
                pre_action_vpid, goal_vpid, scan
            )
        ) from exc
    return path[:pred_horizon]


def multistep_reconstruction_terms(
    predicted_states,
    target_states,
    valid_masks,
    gamma,
):
    """Return weighted numerator/denominator and unweighted per-step MSE."""
    if predicted_states.shape != target_states.shape:
        raise ValueError('predicted_states and target_states must have equal shape')
    if predicted_states.dim() != 3:
        raise ValueError('state tensors must have shape [batch, horizon, state_dim]')
    if valid_masks.shape != predicted_states.shape[:2]:
        raise ValueError('valid_masks must have shape [batch, horizon]')
    if not 0.0 <= gamma <= 1.0:
        raise ValueError('gamma must be in [0, 1]')

    step_mse = F.mse_loss(
        predicted_states,
        target_states,
        reduction='none',
    ).mean(dim=-1)
    discounts = torch.pow(
        torch.full(
            (predicted_states.size(1),),
            gamma,
            dtype=predicted_states.dtype,
            device=predicted_states.device,
        ),
        torch.arange(
            predicted_states.size(1),
            dtype=predicted_states.dtype,
            device=predicted_states.device,
        ),
    )
    weighted_masks = valid_masks.to(step_mse.dtype) * discounts.unsqueeze(0)
    numerator = (step_mse * weighted_masks).sum()
    denominator = weighted_masks.sum()
    return numerator, denominator, step_mse


def migrate_decoder_horizon(
    state_dict,
    checkpoint_state,
    model_keys,
    target_horizon,
    output_layer,
    model_name,
    state_dim=768,
):
    """Expand a single-step decoder head to a requested prediction horizon."""
    if target_horizon < 1:
        raise ValueError('target_horizon must be >= 1')

    prefix = 'module.' if any(
        key.startswith('module.') for key in model_keys
    ) else ''
    weight_key = prefix + output_layer + '.weight'
    bias_key = prefix + output_layer + '.bias'
    if weight_key not in state_dict or bias_key not in state_dict:
        raise RuntimeError(
            '%s checkpoint is missing its final decoder parameters' % model_name
        )

    output_rows = state_dict[weight_key].shape[0]
    if output_rows % state_dim != 0:
        raise RuntimeError(
            'Cannot infer %s horizon from output dimension %d' % (
                model_name, output_rows
            )
        )
    inferred_horizon = output_rows // state_dim
    checkpoint_horizon = checkpoint_state.get(
        'pred_horizon', inferred_horizon
    )
    if checkpoint_horizon != inferred_horizon:
        raise RuntimeError(
            '%s checkpoint metadata says horizon %d but its output layer '
            'has horizon %d' % (
                model_name, checkpoint_horizon, inferred_horizon
            )
        )
    if checkpoint_horizon == target_horizon:
        return state_dict, False
    if checkpoint_horizon != 1:
        raise RuntimeError(
            'Cannot load %s horizon %d into horizon %d; only single-step '
            'checkpoints can be expanded' % (
                model_name, checkpoint_horizon, target_horizon
            )
        )

    migrated_state_dict = dict(state_dict)
    migrated_state_dict[weight_key] = state_dict[weight_key].repeat(
        target_horizon, 1
    )
    migrated_state_dict[bias_key] = state_dict[bias_key].repeat(target_horizon)
    return migrated_state_dict, True
