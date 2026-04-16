# Model Performance Report

## Test Results Summary

**Model:** `checkpoints/best_model.pth`  
**Test Dataset:** 118 samples (Full dataset)  
**Date:** Training completed after 50 epochs

---

## Overall Performance Metrics

### Primary Metrics

- **Overall Accuracy: 84.75%** (100 out of 118 samples correctly classified)
- **Weighted Average Precision: 89.48%**
- **Weighted Average Recall: 84.75%**
- **Weighted Average F1-Score: 83.93%**

### Macro Average Metrics

- **Macro Average Precision: 89.66%**
- **Macro Average Recall: 85.00%**
- **Macro Average F1-Score: 84.20%**

### Agreement Metrics

- **Cohen's Kappa: 0.7711** (Substantial agreement)

---

## Per-Class Performance

### Green Class
- **Samples:** 40
- **Correct Predictions:** 22
- **Accuracy:** 55.00%
- **Precision:** 100.00% (All predictions labeled as "green" are correct)
- **Recall:** 55.00% (Only 55% of actual green samples are detected)
- **F1-Score:** 70.97%

### Pink Class
- **Samples:** 38
- **Correct Predictions:** 38
- **Accuracy:** 100.00% ✅ (Perfect classification!)
- **Precision:** 100.00%
- **Recall:** 100.00%
- **F1-Score:** 100.00%

### Yellow Class
- **Samples:** 40
- **Correct Predictions:** 40
- **Accuracy:** 100.00%  (Perfect classification!)
- **Precision:** 68.97% (Some green samples misclassified as yellow)
- **Recall:** 100.00% (All yellow samples correctly identified)
- **F1-Score:** 81.63%

---

## Confusion Matrix

| Actual \ Predicted | Green | Pink | Yellow |
|-------------------|-------|------|--------|
| **Green**         | 22    | 0    | 18     |
| **Pink**          | 0     | 38   | 0      |
| **Yellow**        | 0     | 0    | 40     |

### Interpretation:
- **Pink**: Perfect classification (38/38)
- **Yellow**: Perfect recall (40/40), but receives 18 false positives from green
- **Green**: Main issue - 18 samples misclassified as yellow (45% error rate)

---

## Error Analysis

### Total Errors: 18 (15.25% error rate)

**Error Breakdown:**
- **Green → Yellow**: 18 misclassifications
  - This represents 45% of all green samples
  - Likely indicates visual similarity between green and yellow signs
  - Or insufficient training data for green class

### No Errors:
- Pink → Any: 0 errors ✅
- Yellow → Any: 0 errors ✅
- Any → Pink: 0 errors ✅
- Any → Yellow: 18 false positives (all from green)

---

## Detailed Classification Report

```
              precision    recall  f1-score   support

       green       1.00      0.55      0.71        40
        pink       1.00      1.00      1.00        38
      yellow       0.69      1.00      0.82        40

    accuracy                           0.85       118
   macro avg       0.90      0.85      0.84       118
weighted avg       0.89      0.85      0.84       118
```

---

## Model Strengths

1. ✅ **Perfect Pink Recognition**: 100% accuracy on pink signs
2. ✅ **Perfect Yellow Recognition**: 100% recall on yellow signs
3. ✅ **High Precision**: Very few false positives overall (except green→yellow)
4. ✅ **Good Overall Accuracy**: 84.75% on full dataset

## Areas for Improvement

1. ⚠️ **Green Class Performance**: 55% accuracy needs improvement
   - **Issue**: 18 green samples misclassified as yellow
   - **Possible Causes**:
     - Similar hand gestures between green and yellow signs
     - Insufficient training examples for green class
     - Feature similarity between green and yellow

2. ⚠️ **Green-Yellow Confusion**: Model struggles to distinguish green from yellow
   - **Recommendation**: 
     - Collect more training data for green class
     - Ensure clear distinction in hand gestures
     - Consider data augmentation specific to green class

---

## Recommendations

### Short-term Improvements

1. **Collect More Green Training Data**
   - Target: 60-80 videos for green class (currently 40)
   - Ensure variety in lighting, angles, and hand positions
   - Focus on clearly distinct gestures from yellow

2. **Data Augmentation**
   - Apply specific augmentations to green class
   - Synthetic data generation if possible

3. **Class Imbalance Adjustment**
   - Current distribution: Green (40), Pink (38), Yellow (40)
   - Aim for balanced classes with 50+ samples each

### Long-term Improvements

1. **Feature Engineering**
   - Investigate what features distinguish green from yellow
   - Consider additional hand keypoint features
   - Temporal feature analysis (motion patterns)

2. **Model Architecture**
   - Consider increasing model capacity
   - Adjust attention mechanisms
   - Experiment with different sequence lengths

3. **Training Strategy**
   - Increase training epochs (currently 50)
   - Adjust learning rate schedule
   - Use class-weighted loss to emphasize green class

---

## Performance Interpretation

### Cohen's Kappa: 0.7711
- **Range**: -1 to 1
- **Interpretation**: Substantial agreement
- **Meaning**: Model performs significantly better than random guessing
- **Level**: Good to excellent

### F1-Score Analysis
- **Pink**: 1.00 (Perfect)
- **Yellow**: 0.82 (Good)
- **Green**: 0.71 (Fair - needs improvement)

---

## Conclusion

The model shows **strong overall performance** (84.75% accuracy) with excellent recognition of pink and yellow signs. The main challenge is distinguishing green from yellow signs, which affects green class accuracy (55%). 

**Overall Assessment**: ✅ **Good performance** with room for improvement in green class classification.

---

*Generated automatically from model evaluation*

