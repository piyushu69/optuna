# Ten Optuna trials with a separate test set

Independent exercise using [Optuna](https://github.com/optuna/optuna), prepared with OpenAI Codex assistance. The experiment uses the released package. It leaves library code unchanged.

I switched from Iris to scikit-learn’s Wine dataset because earlier experiments had already used all Iris rows for validation. Of 178 Wine samples, a stratified split reserved 36 for a single evaluation after selection. Only the remaining 142 rows enter the search.

The seeded random sampler draws C from 0.01 to 100 and gamma from 0.001 to 1 on log scales. Every RBF support vector classifier sees the same four stratified folds. Each fold fits its scaler on training data alone. The split, sampler and shuffled folds use seed 42.

| Trial number (zero-based) | Mean validation macro F1 |
|---|---:|
| 0, 2, 3, 5, 7 | 0.1909 |
| 1 | 0.9857 |
| 4 | 0.9781 |
| 6 | 0.9720 |
| 8 | 0.9929 |
| 9 | 0.9862 |

Trial 8 won with C ≈ 0.16480 and gamma ≈ 0.03752. Refitting that configuration on all 142 development samples yielded 36 correct predictions out of 36 and macro F1 of 1.0000. A single small test partition leaves substantial uncertainty. Half the sampled settings scored only 0.1909 during validation, so reporting only the winner hides the sensitivity to the chosen parameters.

## Reproduce

Copy this directory outside the source tree and use Python 3.11. The tests repeat the search on the development set only. The final command evaluates the winner.

```sh
python -m pip install numpy==2.4.6 scikit-learn==1.9.1 optuna==5.1.0
python -m unittest -v
python tune.py
```
