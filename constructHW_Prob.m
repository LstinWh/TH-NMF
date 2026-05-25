function [H, W, A] = constructHW_Prob(fea, p)

    % H: Hypergraph incidence matrix, H(i,j) is the probability of sample j belonging to hyperedge i
    % W: Hyperedge weight diagonal matrix

    [nSmp, ~] = size(fea);
    G = zeros(nSmp*(p+1),3);

    dist = EuDist2(fea); 
    D = dist.^2;

    sigma = mean(mean(dist));
    A = exp(D / (-sigma^2));

    dump = zeros(nSmp, p+1);
    idx = dump;
    prob_vals = dump; % Store probability values

    temp_dist = dist;
    for j = 1:p+1
        [dump(:,j), idx(:,j)] = min(temp_dist, [], 2);
        for row = 1:nSmp
            prob_vals(row, j) = A(row, idx(row, j));
        end
        temp = (idx(:,j)-1)*nSmp + (1:nSmp)';
        temp_dist(temp) = 1e100;
    end

    row_sum = sum(prob_vals, 2) + eps;
    prob_normalized = prob_vals ./ repmat(row_sum, 1, p+1);

    G(:,1) = repmat((1:nSmp)', [p+1, 1]);
    G(:,2) = idx(:);
    G(:,3) = prob_normalized(:);

    H = sparse(G(:,1), G(:,2), G(:,3), nSmp, nSmp);

    W = diag(sum(A .* H'));
end