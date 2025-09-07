function Accuracy = MultiClassAccuracy(predict_target, test_target)
%% Evaluate the classification accuracy for multiclass classification
% Input:
%       predict_target: k X N vector, predicted result by classifier (one-hot encoded)
%       test_target   : k X N vector, the ground truth label set (one-hot encoded)
%
% Output:
%       Accuracy      : Classifier's accuracy (percentage of correct predictions)

    % Convert one-hot encoding to class labels (find the index of max value in each column)
    [~, predicted_labels] = max(predict_target, [], 1);  % 1 for column-wise max
    [~, true_labels] = max(test_target, [], 1);

    % Calculate the number of correct predictions
    correct_predictions = sum(predicted_labels == true_labels);
    
    % Compute accuracy as the fraction of correct predictions
    Accuracy = correct_predictions / length(true_labels);
end
