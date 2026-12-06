function results = q_train_linear_baseline(instances, min_episodes, mode, resume, target_episodes)

if nargin < 3 || isempty(mode)
    mode = 'full';
end

if nargin < 4 || isempty(resume)
    resume = false;
end

if nargin < 5 || isempty(target_episodes)
    target_episodes = 784;
end

mode = lower(char(mode));

if strcmp(mode, 'smoke') && resume
    error('Smoke mode does not support resuming.');
end

if ~ismember(mode, {'smoke', 'full'})
    error('mode must be ''smoke'' or ''full''.');
end

if exist('q_training_episode_solver', 'file') ~= 2
    error('Missing required function: q_training_episode_solver.m');
end

if nargin < 2 || isempty(min_episodes)
    error('Supply the minimum training episode budget used in the experiment.');
end

if ~iscell(instances)
    error('Training instances must be provided as a cell array.');
end

cfg = struct();

cfg.num_instances = 56;

cfg.initial_weights = [0.30, 0.30, 0.40];
cfg.steps_per_episode = 15;
cfg.no_improvement_limit = 5;

cfg.min_episodes = min_episodes;
cfg.max_episodes = 784;
cfg.stability_interval = 56;
cfg.stable_checks_required = 2;
cfg.stability_rate_tol = 0.05;
cfg.stability_score_tol = 0.005;

cfg.alpha = 0.05;
cfg.gamma = 0.90;
cfg.epsilon_start = 0.30;
cfg.epsilon_decay_per_check = 0.70;
cfg.epsilon_min = 0.10;

cfg.action_steps = [0.01, 0.03];
cfg.weight_min = 0.10;
cfg.weight_max = 0.80;

cfg.breakthrough_bonus = 0.50;
cfg.tradeoff_base = 0.02;
cfg.tradeoff_cap = 0.03;
cfg.max_drop = 0.10;
cfg.reject_penalty = 0.05;
cfg.reward_design = 'appendix_A_three_level';

cfg.tol = 1e-8;

cfg.solver_cfg = struct( ...
    'max_alternations', 5, ...
    'initial_map_value', 0.3);

if strcmp(mode, 'smoke')
    cfg.num_instances = 2;
    cfg.min_episodes = 2;
    cfg.max_episodes = 2;
    cfg.steps_per_episode = 3;
    cfg.stability_interval = 56;
end

if strcmp(mode, 'full')
    validateattributes(target_episodes, {'numeric'}, ...
        {'scalar','integer','>=',56,'<=',784});
    if mod(target_episodes, cfg.num_instances) ~= 0
        error('target_episodes must be a multiple of 56.');
    end
    validateattributes(min_episodes, {'numeric'}, ...
        {'scalar','integer','>=',56,'<=',target_episodes});
    if mod(min_episodes, cfg.num_instances) ~= 0
        error('min_episodes must be a multiple of 56.');
    end
    cfg.max_episodes = target_episodes;
    if numel(instances) ~= cfg.num_instances
        error('Full training requires 56 externally supplied instances.');
    end
elseif numel(instances) < cfg.num_instances
    error('Smoke mode requires at least two instances.');
end

base_directions = [1, -1, 0; 1, 0, -1; 0, 1, -1];
actions = zeros(12, 3);
action_index = 0;
for direction_index = 1:3
    for action_sign = [-1, 1]
        for action_step = cfg.action_steps
            action_index = action_index + 1;
            actions(action_index, :) = ...
                action_sign * action_step * base_directions(direction_index, :);
        end
    end
end
num_actions = size(actions, 1);

feature_count = numel(local_features( ...
    cfg.initial_weights, [0, 0, 0], [0, 0, 0], ...
    [0, 0, 0], 0, cfg));
theta = zeros(feature_count, num_actions);

logs = struct( ...
    'episode', {}, 'instance_id', {}, 'step', {}, ...
    'action', {}, ...
    'weights_before', {}, 'weights_proposed', {}, ...
    'candidate_f', {}, 'reward', {}, 'reason', {}, ...
    'reference_updated', {}, 'reference_f', {}, ...
    'epsilon', {}, 'td_error', {});

stability = struct( ...
    'episode', {}, ...
    'success_rate', {}, ...
    'mean_final_score', {}, ...
    'change_in_success_rate', {}, ...
    'change_in_score', {}, ...
    'stable', {});

episode_instance = nan(cfg.max_episodes, 1);
episode_valid = false(cfg.max_episodes, 1);
episode_success = false(cfg.max_episodes, 1);
episode_final_score = nan(cfg.max_episodes, 1);
episode_final_f = nan(cfg.max_episodes, 3);
episode_rewards = nan(cfg.max_episodes, 1);
episode_best_weights = nan(cfg.max_episodes, 3);

stable_count = 0;
stop_reason = 'maximum_episodes';

start_episode = 1;

if resume
    final_file = 'q_linear_paper_full.mat';
    checkpoint_file = 'q_paper_checkpoint.mat';

    prior = [];

    if exist(final_file, 'file') == 2
        saved = load(final_file, 'results');
        if isfield(saved, 'results')
            prior = saved.results;
        end
    end

    if exist(checkpoint_file, 'file') == 2
        saved = load(checkpoint_file, 'checkpoint');
        if isfield(saved, 'checkpoint')
            if isempty(prior) || ...
                    saved.checkpoint.completed_episodes > ...
                    prior.completed_episodes
                prior = saved.checkpoint;
            end
        end
    end

    if isempty(prior)
        error('No full-training result or checkpoint was found.');
    end

    completed = prior.completed_episodes;

    if completed >= target_episodes
        error('Saved training has already reached episode %d.', ...
            completed);
    end

    if mod(completed, prior.cfg.num_instances) ~= 0
        error(['Saved episode is in the middle of an instance cycle; ' ...
               'this checkpoint cannot be resumed by this version.']);
    end

    if ~isfield(prior.cfg, 'reward_design') || ...
            ~strcmp(prior.cfg.reward_design, 'appendix_A_three_level') || ...
            ~isequal(size(prior.theta), [feature_count, num_actions]) || ...
            prior.cfg.num_instances ~= cfg.num_instances || ...
            ~isequal(prior.cfg.initial_weights, ...
                     [0.30, 0.30, 0.40]) || ...
            prior.cfg.solver_cfg.max_alternations ~= cfg.solver_cfg.max_alternations
        error('Saved state does not match the current training design.');
    end

    if prior.cfg.min_episodes ~= min_episodes
        error('The minimum episode budget must match the saved training run.');
    end

    cfg = prior.cfg;
    cfg.max_episodes = target_episodes;

    theta = prior.theta;
    logs = prior.logs;
    stability = prior.stability;

    remaining = target_episodes - completed;

    episode_instance = [ ...
        prior.episode_instance(:); nan(remaining, 1)];

    episode_valid = [ ...
        prior.episode_valid(:); false(remaining, 1)];

    episode_success = [ ...
        prior.episode_success(:); false(remaining, 1)];

    episode_final_score = [ ...
        prior.episode_final_score(:); nan(remaining, 1)];

    episode_final_f = [ ...
        prior.episode_final_f; nan(remaining, 3)];

    episode_rewards = [ ...
        prior.episode_rewards(:); nan(remaining, 1)];

    episode_best_weights = [ ...
        prior.episode_best_weights; nan(remaining, 3)];

    stable_count = 0;
    for k = numel(stability):-1:1
        if stability(k).stable
            stable_count = stable_count + 1;
        else
            break;
        end
    end

    rng(prior.rng_state);
    start_episode = completed + 1;

    fprintf('Resuming training from episode %d to %d.\n', ...
        start_episode, target_episodes);
end

for ep = start_episode:cfg.max_episodes

    if mod(ep - 1, cfg.num_instances) == 0
        case_order = randperm(cfg.num_instances);
    end
    position = mod(ep - 1, cfg.num_instances) + 1;
    instance_id = case_order(position);

    episode_instance(ep) = instance_id;
    p = instances{instance_id};

    weights = cfg.initial_weights;

    initial = local_solve(p, weights, cfg.solver_cfg);

    if ~initial.ok
        error('Episode %d: initial solve failed: %s', ep, initial.reason);
    end

    initial_f = reshape(initial.f, 1, 3);
    current = initial;
    reference = initial;
    reference_weights = weights;
    evaluated_weights = weights;
    no_improvement_count = 0;
    found_initial_dominator = false;

    episode_valid(ep) = true;
    episode_rewards(ep) = 0;

    epsilon = max( ...
        cfg.epsilon_min, ...
        cfg.epsilon_start * ...
        cfg.epsilon_decay_per_check ^ ...
        floor((ep - 1) / cfg.stability_interval));

    for step = 1:cfg.steps_per_episode

        state = local_features( ...
            weights, current.f, initial_f, reference.f, step - 1, cfg);

        valid = local_valid_actions( ...
            weights, actions, evaluated_weights, cfg);

        available = find(valid);
        if isempty(available)
            break;
        end

        if rand < epsilon
            action = available(randi(numel(available)));
        else
            action_values = theta' * state;
            action_values(~valid(:)) = -inf;
            [~, action] = max(action_values);
        end

        weights_before = weights;
        proposed = weights + actions(action, :);
        evaluated_weights(end + 1, :) = proposed;

        candidate = local_solve(p, proposed, cfg.solver_cfg);

        if ~candidate.ok
            error('Episode %d, step %d: candidate solve failed: %s', ...
                ep, step, candidate.reason);
        end

        info = local_reward(initial_f, reference.f, candidate.f, cfg);

        weights = proposed;
        current = candidate;
        if info.update_reference
            reference = candidate;
            reference_weights = proposed;
            found_initial_dominator = true;
            no_improvement_count = 0;
        else
            no_improvement_count = no_improvement_count + 1;
        end

        terminal = (step == cfg.steps_per_episode) || ...
            (no_improvement_count >= cfg.no_improvement_limit);

        if terminal
            future_value = 0;
        else
            next_state = local_features( ...
                weights, current.f, initial_f, reference.f, step, cfg);

            next_valid = local_valid_actions( ...
                weights, actions, evaluated_weights, cfg);

            if any(next_valid)
                next_values = theta' * next_state;
                future_value = max( ...
                    next_values(next_valid(:)));
            else
                future_value = 0;
                terminal = true;
            end
        end

        td_error = info.reward + ...
            cfg.gamma * future_value - ...
            theta(:, action)' * state;

        theta(:, action) = theta(:, action) + ...
            cfg.alpha * td_error * state;

        episode_rewards(ep) = ...
            episode_rewards(ep) + info.reward;

        logs(end + 1) = struct( ...
            'episode', ep, ...
            'instance_id', instance_id, ...
            'step', step, ...
            'action', action, ...
            'weights_before', weights_before, ...
            'weights_proposed', proposed, ...
            'candidate_f', reshape(candidate.f, 1, 3), ...
            'reward', info.reward, ...
            'reason', info.reason, ...
            'reference_updated', info.update_reference, ...
            'reference_f', reshape(reference.f, 1, 3), ...
            'epsilon', epsilon, ...
            'td_error', td_error);

        if terminal
            break;
        end
    end

    episode_final_score(ep) = local_score(reference.f, initial_f);
    episode_final_f(ep, :) = reshape(reference.f, 1, 3);
    episode_best_weights(ep, :) = reference_weights;
    episode_success(ep) = found_initial_dominator;

    fprintf(['Episode %d/%d | case %d | success %d | ' ...
             'final S0 %.4f\n'], ...
        ep, cfg.max_episodes, instance_id, ...
        episode_success(ep), episode_final_score(ep));

    if mod(ep, cfg.stability_interval) == 0 && ...
            strcmp(mode, 'full')

        block = (ep - cfg.stability_interval + 1):ep;
        valid_block = block(episode_valid(block));

        if isempty(valid_block)
            rate = NaN;
            mean_score = NaN;
        else
            rate = mean(episode_success(valid_block));
            mean_score = mean( ...
                episode_final_score(valid_block));
        end

        delta_rate = NaN;
        delta_score = NaN;
        is_stable = false;

        if ~isempty(stability) && ...
                isfinite(rate) && ...
                isfinite(stability(end).success_rate)

            delta_rate = abs( ...
                rate - stability(end).success_rate);

            delta_score = abs( ...
                mean_score - ...
                stability(end).mean_final_score);

            is_stable = ...
                delta_rate <= cfg.stability_rate_tol && ...
                delta_score < cfg.stability_score_tol;

            if is_stable
                stable_count = stable_count + 1;
            else
                stable_count = 0;
            end
        end

        stability(end + 1) = struct( ...
            'episode', ep, ...
            'success_rate', rate, ...
            'mean_final_score', mean_score, ...
            'change_in_success_rate', delta_rate, ...
            'change_in_score', delta_score, ...
            'stable', is_stable);

        fprintf(['Stability at episode %d | success %.3f | ' ...
                 'mean S0 %.4f | stable checks %d\n'], ...
            ep, rate, mean_score, stable_count);

        checkpoint = local_results( ...
            theta, cfg, actions, logs, stability, ...
            episode_instance, episode_valid, ...
            episode_success, episode_final_score, ...
            episode_final_f, episode_rewards, ...
            episode_best_weights, ep, 'in_progress');

        save('q_paper_checkpoint.mat', ...
             'checkpoint', '-v7.3');

        if ep >= cfg.min_episodes && ...
                rate > 0 && ...
                stable_count >= cfg.stable_checks_required
            stop_reason = 'empirical_stability';
            break;
        end
    end
end

completed_episodes = ep;

results = local_results( ...
    theta, cfg, actions, logs, stability, ...
    episode_instance, episode_valid, ...
    episode_success, episode_final_score, ...
    episode_final_f, episode_rewards, ...
    episode_best_weights, completed_episodes, stop_reason);

save(['q_linear_paper_' mode '.mat'], ...
     'results', '-v7.3');

fprintf('Training finished at episode %d: %s\n', ...
    completed_episodes, stop_reason);
end

function sol = local_solve(p, weights, solver_cfg)
try
    sol = q_training_episode_solver( ...
        p, weights, solver_cfg);

    if ~isstruct(sol) || ~isfield(sol, 'ok') || ...
            ~sol.ok || ~isfield(sol, 'f') || ...
            numel(sol.f) ~= 3 || ...
            any(~isfinite(sol.f(:))) || ...
            any(sol.f(:) < -1e-8) || ...
            any(sol.f(:) > 1 + 1e-8)

        reason = 'No complete feasible route with objectives in [0,1] was returned';

        if isstruct(sol) && isfield(sol, 'ok') && ~sol.ok && ...
                isfield(sol, 'reason')
            reason = sol.reason;
        elseif isstruct(sol) && isfield(sol, 'f') && ...
                numel(sol.f) == 3 && all(isfinite(sol.f(:)))
            reason = sprintf('Objective vector outside [0,1]: [%.6g %.6g %.6g]', ...
                sol.f(1), sol.f(2), sol.f(3));
        end

        sol = struct('ok', false, 'reason', reason);
    end
catch ME
    sol = struct('ok', false, 'reason', ME.message);
end
end

function info = local_reward(f0, fref, f, cfg)
f0 = reshape(f0, 1, 3);
fref = reshape(fref, 1, 3);
f = reshape(f, 1, 3);

G0 = mean(max(f - f0, 0));
L0 = mean(max(f0 - f, 0));
S0 = G0 - L0;
D0 = max(max(f0 - f, 0));
Sref = local_score(fref, f0);

candidate_dominates = local_dominates(f, fref, cfg.tol);
reference_dominates = local_dominates(fref, f, cfg.tol);

if candidate_dominates
    reward = cfg.breakthrough_bonus + S0 - Sref;
    reason = 'reference_improved';
elseif ~reference_dominates && S0 > 0 && D0 <= cfg.max_drop
    reward = cfg.tradeoff_base + min(S0, cfg.tradeoff_cap);
    reason = 'favorable_tradeoff';
else
    reward = -cfg.reject_penalty - L0;
    reason = 'rejected';
end

info = struct('reward', reward, ...
              'reason', reason, ...
              'update_reference', candidate_dominates);
end

function yes = local_dominates(a, b, tol)
yes = all(a >= b - tol) && any(a > b + tol);
end

function score = local_score(f, f0)
f = reshape(f, 1, 3);
f0 = reshape(f0, 1, 3);

gain = mean(max(f - f0, 0));
loss = mean(max(f0 - f, 0));

score = gain - loss;
end

function state = local_features(weights, f, f0, fref, completed_steps, cfg)
f = reshape(f, 1, 3);
f0 = reshape(f0, 1, 3);
fref = reshape(fref, 1, 3);
state = [ ...
    1; ...
    weights(:); ...
    (f - f0)'; ...
    f0(:); ...
    (f - fref)'; ...
    (cfg.steps_per_episode - completed_steps) / cfg.steps_per_episode];
end

function valid = local_valid_actions(weights, actions, evaluated_weights, cfg)
valid = false(1, size(actions, 1));
for a = 1:size(actions, 1)
    candidate_weights = weights + actions(a, :);
    already_evaluated = any(all( ...
        abs(evaluated_weights - candidate_weights) <= cfg.tol, 2));
    valid(a) = local_weights_ok(candidate_weights, cfg) && ...
        ~already_evaluated;
end
end

function ok = local_weights_ok(w, cfg)
ok = all(isfinite(w)) && ...
     all(w >= cfg.weight_min - cfg.tol) && ...
     all(w <= cfg.weight_max + cfg.tol) && ...
     abs(sum(w) - 1) <= cfg.tol;
end

function out = local_results( ...
    theta, cfg, actions, logs, stability, ...
    episode_instance, episode_valid, ...
    episode_success, episode_final_score, ...
    episode_final_f, episode_rewards, ...
    episode_best_weights, completed_episodes, stop_reason)

idx = 1:completed_episodes;

out = struct( ...
    'theta', theta, ...
    'cfg', cfg, ...
    'actions', actions, ...
    'logs', logs, ...
    'stability', stability, ...
    'episode_instance', episode_instance(idx), ...
    'episode_valid', episode_valid(idx), ...
    'episode_success', episode_success(idx), ...
    'episode_final_score', ...
        episode_final_score(idx), ...
    'episode_final_f', ...
        episode_final_f(idx, :), ...
    'episode_rewards', episode_rewards(idx), ...
    'episode_best_weights', episode_best_weights(idx, :), ...
    'completed_episodes', completed_episodes, ...
    'stop_reason', stop_reason, ...
    'rng_state', rng);
end

