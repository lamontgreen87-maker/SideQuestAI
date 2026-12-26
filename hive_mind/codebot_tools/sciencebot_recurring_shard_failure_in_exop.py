# sciencebot_recurring_shard_failure_in_exop.py
import numpy as np

def calculate_correlation(observed_data):
    """
    Calculate the Pearson correlation coefficient between observed exoplanet radius (pl_rade)
    and mass (pl_bmasse).
    """
    # Extract real fields from rows – never fake data with np.random.
    pl_rade = observed_data['pl_rade']
    pl_bmasse = observed_data['pl_bmasse']

    if not all(np.isfinite(pl_rade)) or not all(np.isfinite(pl_bmasse)):
        raise ValueError("Data must be finite.")

    return np.corrcoef(pl_rade, pl_bmasse)[0, 1]


def shuffle_null_distribution(observed_data, n_shuffles=200):
    """
    Generate a null distribution of correlation coefficients by shuffling the mass field.
    """
    correlations = []
    for _ in range(n_shuffles):
        shuffled_mass = np.random.permutation(observed_data['pl_bmasse'])
        corr = calculate_correlation({**observed_data, 'pl_bmasse': shuffled_mass})
        correlations.append(corr)

    return np.array(correlations)


def main():
    """
    Compute the observed correlation and compare it to the null distribution.
    Prints a simple PASS/FAIL message based on whether the observed corr is significantly higher.
    """
    # Example data – replace with actual exoplanet catalog loading logic.
    example_data = {
        'pl_rade': np.array([1.2, 1.5, 1.8]),
        'pl_bmasse': np.array([0.9, 1.3, 1.7])
    }

    observed_corr = calculate_correlation(example_data)
    null_dist = shuffle_null_distribution(example_data)

    # Significance threshold (e.g., p < 0.05).
    significance_threshold = 0.05
    p_value = np.mean(np.abs(observed_corr) > np.abs(null_dist))

    if p_value < significance_threshold:
        print(f"SEC2_OUT={observed_corr:.6g} | aux=PASS")
    else:
        print("FAIL: Observed correlation not significantly higher than null distribution.")

if __name__ == "__main__":
    main()
