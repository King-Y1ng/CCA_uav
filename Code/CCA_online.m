function result = CCA_online(p, model_file, K)

if nargin < 3 || isempty(K)
    K = 10;
end
validateattributes(K, {'numeric'}, {'scalar','integer','positive','finite'});

saved = load(model_file);
if isfield(saved, 'results')
    model = saved.results;
elseif isfield(saved, 'checkpoint')
    model = saved.checkpoint;
else
    error('Model file must contain results or checkpoint.');
end

Theta = model.theta;
actions = model.actions;
assert(isequal(size(Theta), [14,12]) && all(isfinite(Theta(:))));
assert(isequal(size(actions), [12,3]) && all(isfinite(actions(:))));

weights = [0.3,0.3,0.4];
tol = 1e-8;
cfg = struct('max_alternations',5,'initial_map_value',0.3);
if isfield(model.cfg, 'solver_cfg')
    cfg = model.cfg.solver_cfg;
    cfg.max_alternations = 5;
    cfg.initial_map_value = 0.3;
end

clock = tic;
initial = q_training_episode_solver(p, weights, cfg);
if ~initial.ok || numel(initial.f) ~= 3 || any(~isfinite(initial.f(:)))
    error('Initial route solve failed.');
end

f0 = reshape(initial.f,1,3);
f = f0;
reference = initial;
fref = f0;
reference_weights = weights;
evaluated_weights = weights;
improved = false;
c = 0;
iterations = 0;
num_solves = 1;
termination = 'max_iterations';

for k = 1:K
    state = [1; weights(:); (f-f0)'; f0(:); (f-fref)'; (K-k+1)/K];

    proposed = weights + actions;
    valid = all(isfinite(proposed),2) & ...
        all(proposed >= 0.10-tol,2) & ...
        all(proposed <= 0.80+tol,2) & ...
        abs(sum(proposed,2)-1) <= tol;

    for a = 1:size(actions,1)
        if any(all(abs(evaluated_weights-proposed(a,:)) <= tol,2))
            valid(a) = false;
        end
    end

    if ~any(valid)
        termination = 'no_feasible_action';
        break;
    end

    values = Theta' * state;
    values(~valid) = -inf;
    [~,action] = max(values);
    weights = proposed(action,:);
    evaluated_weights(end+1,:) = weights;

    candidate = q_training_episode_solver(p, weights, cfg);
    num_solves = num_solves + 1;
    if ~candidate.ok || numel(candidate.f) ~= 3 || any(~isfinite(candidate.f(:)))
        error('Inner optimization failed at outer iteration %d.', k);
    end

    f = reshape(candidate.f,1,3);
    if all(f >= fref-tol) && any(f > fref+tol)
        reference = candidate;
        reference_weights = weights;
        fref = f;
        improved = true;
        c = 0;
    elseif improved
        c = c + 1;
    end

    iterations = k;
    if improved && c > 5
        termination = 'no_reference_improvement';
        break;
    end
end

result = reference;
result.weights = reference_weights;
result.initial_f = f0;
result.final_f = fref;
result.initial_sum = sum(f0);
result.final_sum = sum(fref);
result.gain_sum = sum(fref-f0);
result.success = improved;
result.num_solves = num_solves;
result.outer_iterations = iterations;
result.outer_termination = termination;
result.seconds = toc(clock);

end
