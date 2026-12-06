function [f, monitor_paths] = q_training_evaluate( ...
    x_sol, comm_quality_map, p)

    M = p.numMonitoringDrones;
    H = p.numTimeNodes;
    N = p.N;

    if H < 3
        error('numTimeNodes 至少为 3。');
    end

    monitoring_steps = H - 2;
    if monitoring_steps > N
        error('监测时间节点数超过网格节点数。');
    end

    num_x = M * H * N;

    if numel(x_sol) < num_x
        error('x_sol 的长度不足以提取监测无人机路径。');
    end

    if ~isequal(size(comm_quality_map), [N,H])
        error('通信质量图的尺寸必须为 N × numTimeNodes。');
    end

    risk = p.random_probs(:);

    if numel(risk) ~= N || any(~isfinite(risk)) || any(risk < 0)
        error('random_probs 必须包含 N 个非负、有限的风险值。');
    end

    x_array = reshape(x_sol(1:num_x), [N,H,M]);

    monitor_paths = cell(M,1);
    visited_nodes = false(N,1);

    search_sum = 0;
    communication_sum = 0;

    for m = 1:M
        path = zeros(1,H);

        for t = 1:H
            [value, v] = max(x_array(:,t,m));

            if value <= 0.5
                error('无人机 %d 在时间索引 %d 没有有效位置。', m, t);
            end

            path(t) = v;

            visited_nodes(v) = true;

            communication_sum = communication_sum + ...
                comm_quality_map(v,t);

            if t >= 2 && t <= H-1
                search_sum = search_sum + risk(v);
            end
        end

        monitor_paths{m} = path;
    end

    sorted_risk = sort(risk, 'descend');

    search_denominator = ...
        M * sum(sorted_risk(1:monitoring_steps));

    if search_denominator <= 0
        error('搜索收益归一化分母必须大于 0。');
    end

    coverage_denominator = min(N, M*H);
    communication_denominator = M*H;

    f_search = search_sum / search_denominator;
    f_cover = nnz(visited_nodes) / coverage_denominator;
    f_comm = communication_sum / communication_denominator;

    f = [f_search, f_cover, f_comm];
end