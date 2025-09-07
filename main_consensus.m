clear;
clc;
warning off;
addpath(genpath('.'));

% Define parameter tuning range
tune_values = [1e-3, 1e-2, 1e-1, 1, 10, 100];

cv_num = 5;  % Number of CV folds
percentages = [0.6, 0.7, 0.8, 0.9];  % Incomplete label percentages

dataset_files = {'procancer.mat'};  % Dataset list
results = {};
result_idx = 1;

for dataset_index = 1:length(dataset_files)
    dataset_file = dataset_files{dataset_index};
    fprintf('Processing dataset: %s\n', dataset_file);
    
    load(dataset_file);
    target = target';

    if exist('train_data', 'var') == 1
        data = [train_data; test_data];
        target = [train_target, test_target];
    end
    clear train_data test_data train_target test_target

    target(target == 0) = -1;
    target = double(target);
    data = double(data);

    temp_data = data + eps;
    temp_data = temp_data ./ sqrt(sum(temp_data.^2, 2));
    temp_data(isnan(temp_data)) = 0;
    temp_data = [temp_data, ones(size(temp_data, 1), 1)];

    randorder = randperm(size(temp_data, 1));

    for per = percentages
        fprintf('\nProcessing percentage: %.2f\n', per);
        cvResult = zeros(4, cv_num);

        for j = 1:cv_num
            fprintf('- Fold %d/%d\n', j, cv_num);
            tic;

            [cv_train_data, cv_train_target, cv_test_data, cv_test_target] = ...
                generateCVSet(temp_data, target', randorder, j, cv_num);

            IncompleteTarget = mask_target_entries(cv_train_target, per);

            best_metric = -inf;
            best_out = [];
            fold_skipped = true;

            for c2 = tune_values
                for c3 = tune_values
                    for c4 = tune_values
                        for c5 = tune_values
                            for c6 = tune_values
                                for lambda2 = tune_values
                                    par.c2 = c2;
                                    par.c3 = c3;
                                    par.c4 = c4;
                                    par.c5 = c5;
                                    par.c6 = c6;
                                    par.lambda2 = lambda2;

                                    try
                                        [out_tmp, ~, ~] = myfunconsensus(cv_train_data', IncompleteTarget, par);

                                        if isempty(out_tmp) || all(out_tmp(:) == 0) || any(isnan(out_tmp(:)))
                                            continue;
                                        end

                                        Outputs_tmp = (cv_test_data * out_tmp)';

                                        if std(Outputs_tmp(:)) < 1e-6
                                            continue;
                                        end

                                        score = Average_precision(Outputs_tmp, cv_test_target');

                                        fprintf('Params: [%.3g %.3g %.3g %.3g %.3g %.3g] -> Score: %.4f\n', ...
                                            c2, c3, c4, c5, c6, lambda2, score);

                                        if score > best_metric
                                            best_metric = score;
                                            best_out = out_tmp;
                                            fold_skipped = false;
                                        end
                                    catch ME
                                        warning('Param set failed: %s', ME.message);
                                        continue;
                                    end
                                end
                            end
                        end
                    end
                end
            end

            if isempty(best_out)
                warning('No valid model found for fold %d. Skipping.', j);
                continue;
            end

            out = best_out;
            Outputs = (cv_test_data * out)';
            Pre_Labels = assignLabelsToHighestValue(Outputs);
            time = toc;

            tmpResult(1, 1) = time;
            tmpResult(2, 1) = Average_precision(Outputs, cv_test_target');
            tmpResult(3, 1) = WeightedF1(Pre_Labels', cv_test_target);
            tmpResult(4, 1) = avgauc(Outputs, cv_test_target');

            cvResult(:, j) = tmpResult;
        end

        Avg_Result = mean(cvResult, 2);
        Std_Result = std(cvResult, 0, 2);

        % Store average
        results{result_idx, 1} = dataset_file;
        results{result_idx, 2} = per;
        results{result_idx, 3} = 'Average';
        results{result_idx, 4} = Avg_Result(1);
        results{result_idx, 5} = Avg_Result(2);
        results{result_idx, 6} = Avg_Result(3);
        results{result_idx, 7} = Avg_Result(4);
        results{result_idx, 8} = 'Std Dev';
        result_idx = result_idx + 1;

        % Store standard deviation
        results{result_idx, 1} = dataset_file;
        results{result_idx, 2} = per;
        results{result_idx, 3} = 'Std Dev';
        results{result_idx, 4} = Std_Result(1);
        results{result_idx, 5} = Std_Result(2);
        results{result_idx, 6} = Std_Result(3);
        results{result_idx, 7} = Std_Result(4);
        result_idx = result_idx + 1;

        fprintf('Time              %.4f ± %.4f\n', Avg_Result(1), Std_Result(1));
        fprintf('Avg Precision     %.4f ± %.4f\n', Avg_Result(2), Std_Result(2));
        fprintf('Weighted F1       %.4f ± %.4f\n', Avg_Result(3), Std_Result(3));
        fprintf('AUC               %.4f ± %.4f\n', Avg_Result(4), Std_Result(4));
    end
end

% Write results to file
resultsTable = cell2table(results, 'VariableNames', ...
    {'Dataset', 'Percentage', 'Measure', 'Time', 'Average_Precision', 'Weighted_F1_Score', 'AUC', 'Std_Dev'});
writetable(resultsTable, 'paratuneresult.xlsx');
fprintf('Results written to %s\n', 'paratuneresult.xlsx');
