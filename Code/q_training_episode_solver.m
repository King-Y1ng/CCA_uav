function sol = q_training_episode_solver(p, weights, cfg)

if nargin < 3 || isempty(cfg), cfg = struct(); end
if ~isfield(cfg, 'max_alternations'), cfg.max_alternations = 5; end
if ~isfield(cfg, 'initial_map_value'), cfg.initial_map_value = 0.3; end
if ~isfield(cfg, 'tau'), cfg.tau = 1e-6; end
if ~isfield(cfg, 'update_map'), cfg.update_map = @q_update_communication_map; end

weights = weights(:)';
assert(numel(weights) == 3 && all(isfinite(weights)) && ...
    all(weights >= 0) && abs(sum(weights) - 1) <= 1e-8, ...
    'Invalid weight vector.');
validateattributes(cfg.max_alternations, {'numeric'}, ...
    {'scalar','integer','positive','finite'});
validateattributes(cfg.tau, {'numeric'}, {'scalar','positive','finite'});
validateattributes(cfg.initial_map_value, {'numeric'}, ...
    {'scalar','real','finite','>=',0,'<=',1});
assert(isa(cfg.update_map, 'function_handle'), 'Invalid map update function.');
if strcmp(func2str(cfg.update_map), 'q_update_communication_map') && ...
        isempty(which('q_update_communication_map'))
    error('Provide q_update_communication_map.m or cfg.update_map.');
end

N = p.N;
T = p.numTimeNodes;
map = cfg.initial_map_value * ones(N, T);
relay_warm = [];
previous_f = [];
convergence_counter = 0;

sol = struct('ok', false, 'reason', '', 'weights', weights, ...
    'f', [-inf, -inf, -inf], 'monitor_paths', {{}}, ...
    'relay_paths', {{}}, 'x', [], 'relay_x', [], ...
    'comm_map', [], 'alternations', 0, 'best_iteration', 0, ...
    'best_score', -inf, 'history', [], 'termination', '');

history = nan(cfg.max_alternations, 5);

try
    x = local_monitor(weights, map, [], p);
catch ME
    sol.reason = ME.message;
    sol.termination = 'initial_monitor_failed';
    return;
end

for l = 1:cfg.max_alternations
    try
        [map_feedback, relay_paths, relay_x] = ...
            q_optimize_relay(x, relay_warm, p);
        if isempty(relay_x)
            error('Relay MILP has no feasible incumbent.');
        end
        local_validate_map(map_feedback, N, T);

        x_new = local_monitor(weights, map_feedback, x, p);
        map_eval = cfg.update_map(x_new, relay_x, p);
        local_validate_map(map_eval, N, T);

        [f, monitor_paths] = q_training_evaluate(x_new, map_eval, p);
        f = f(:)';
        if numel(f) ~= 3 || any(~isfinite(f)) || ...
                any(f < -1e-8) || any(f > 1 + 1e-8)
            error('Invalid normalized performance vector.');
        end

        score = weights * f';
        history(l,:) = [l, f, score];
        sol.alternations = l;

        if ~sol.ok || score > sol.best_score
            sol.ok = true;
            sol.reason = '';
            sol.f = f;
            sol.monitor_paths = monitor_paths;
            sol.relay_paths = relay_paths;
            sol.x = x_new;
            sol.relay_x = relay_x;
            sol.comm_map = map_eval;
            sol.best_score = score;
            sol.best_iteration = l;
        end

        if l >= 2 && sum(abs(f - previous_f)) < cfg.tau
            convergence_counter = convergence_counter + 1;
        else
            convergence_counter = 0;
        end

        previous_f = f;
        x = x_new;
        relay_warm = relay_x;

        if convergence_counter >= 3
            sol.termination = 'performance_stable';
            break;
        end
    catch ME
        if sol.ok
            sol.reason = sprintf('Iteration %d failed: %s', l, ME.message);
            sol.termination = 'later_iteration_failed';
        else
            sol.reason = ME.message;
            sol.termination = 'no_feasible_complete_iteration';
        end
        break;
    end
end

if isempty(sol.termination)
    sol.termination = 'max_alternations';
end
sol.history = history(1:sol.alternations, :);

if sol.ok && isfield(p, 'verbose') && p.verbose
    fprintf('Alternating MILP: best iteration %d / %d, score %.6f\n', ...
        sol.best_iteration, sol.alternations, sol.best_score);
end
end

function x = local_monitor(weights, map, warm, p)
[x, cplex_m] = q_optimize_monitor( ...
    weights(1), weights(2), weights(3), map, warm, p);
if isempty(x) || ~isfield(cplex_m.Solution, 'x') || ...
        isempty(cplex_m.Solution.x)
    error('Monitoring MILP has no feasible incumbent.');
end
end

function local_validate_map(map, N, T)
if ~isequal(size(map), [N, T]) || any(~isfinite(map(:))) || ...
        any(map(:) < 0) || any(map(:) > 1)
    error('Invalid communication quality map.');
end
end
