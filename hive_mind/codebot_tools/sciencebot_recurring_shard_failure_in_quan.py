import math

def compute_propagation_speed(beta, delta):
    """Compute the propagation speed of Majorana modes in a quantum-critical spin chain.

    Parameters
    ----------
    beta : float
        Zeeman field strength (linear ramp).
    delta : float
        Spin-orbit coupling parameter.

    Returns
    -------
    v_prop : float
        Propagation speed of Majorana modes.
    """
    # Example formula: v = sqrt(beta * delta)
    return math.sqrt(beta * delta) if beta > 0 and delta > 0 else None

if __name__ == '__main__':
    print('Module loaded successfully.')
