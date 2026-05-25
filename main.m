clear all 
clc
load('COIL100.mat');	
nClass = length(unique(gnd));
fea=double(fea);
 
[labels,index]=sort(gnd,'ascend');
gnd=labels;
fea=fea(index,:);
fea=double(fea);
fea = NormalizeFea(fea); 
 
maxRun = 1; 
LabelsRatio=0.1;
SelectClasses=nClass; 

% Hyperparameter settings
p = 2;
beta = 1000;
k = 3;

all_results = zeros(maxRun, 7);
time_results = zeros(maxRun, 1);      % Record total runtime
iter_time_results = zeros(maxRun, 1); % Record pure iteration runtime

%% 1. Loop experiments
fprintf('Start running %d experiments...\n', maxRun);

for h = 1:maxRun
     [X,SampGnd,SampNum]=CreatSampleDatasets(fea,SelectClasses,gnd,nClass,LabelsRatio);
     
     Options.maxIter = 5;
     Options.p = p;         
     Options.beta = beta;   
     Options.k = k;         
     Options.SampNum = SampNum;
     Options.SampGnd = SampGnd;
     Options.SelectClasses = SelectClasses;
     
     % Calculate total time and receive iteration time iter_t
     tic; 
     [~, V, ~, iter_t] = THNMF(X, Options);
     time_results(h) = toc; 
     
     iter_time_results(h) = iter_t; 
     
     [~, label] = max(V');
     results = ClusteringEvaluationMetrics(SampGnd(SampNum+1:end), label(SampNum+1:end));
     all_results(h, :) = results;
     
     % Single output: Total time vs Iteration time
     fprintf(' %2d , Acc: %.4f, NMI: %.4f | Total Time: %.4fs, Iter Time: %.4fs\n', ...
         h, results(1), results(2), time_results(h), iter_time_results(h));
end
 
%% 2. Calculate and display average results
avg_results = mean(all_results, 1);
std_results = std(all_results, 0, 1);

avg_time = mean(time_results);
std_time = std(time_results);
avg_iter_time = mean(iter_time_results);
std_iter_time = std(iter_time_results);

fprintf('\n================ Average Metrics ================\n');
fprintf('Accuracy (Acc):    %.4f ± %.4f\n', avg_results(1), std_results(1));
fprintf('Normalized MI:     %.4f ± %.4f\n', avg_results(2), std_results(2));
fprintf('Purity:            %.4f ± %.4f\n', avg_results(3), std_results(3));
fprintf('Adj Rand Index:    %.4f ± %.4f\n', avg_results(4), std_results(4));
fprintf('Recall:            %.4f ± %.4f\n', avg_results(5), std_results(5));
fprintf('F-score:           %.4f ± %.4f\n', avg_results(6), std_results(6));
fprintf('Entropy:           %.4f ± %.4f\n', avg_results(7), std_results(7));
fprintf('--------------------------------------------------\n');
fprintf('Total Time (s):    %.4f ± %.4f\n', avg_time, std_time);
fprintf('Iterative Time(s): %.4f ± %.4f\n', avg_iter_time, std_iter_time);
fprintf('==================================================\n');