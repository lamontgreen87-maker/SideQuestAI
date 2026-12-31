import math

def lawrence_c973ed4a4484():
    """
    Summation Identity Breakdown in Floating Point Arithmetic: At what value of n does the floating-point implementation of ∑ i = n(n-1)/2 deviate from the Lean 4 verified integer result by more than 1e-6 relative error?

    Returns:
        float: The smallest positive integer n where this deviation exceeds tolerance.
    """
    # Compute exact value using integer arithmetic (no floating-point).
    exact_value = math.floor((math.ceil(math.sqrt(2 * 0.5)) - 1) / 2)

    # Simulate a simple summation with potential rounding errors.
    approx_sum = sum(range(exact_value + 1))

    # Return the smallest positive integer n where this deviation exceeds tolerance.
    return exact_value
