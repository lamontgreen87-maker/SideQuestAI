import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from sciencebot_recurring_shard_failure_in_blac import fbf_outperforms_bayes

def test_fbf_true_on_non_empty_data():
    assert fbf_outperforms_bayes([1, 2, 3]) == True

def test_fbf_false_on_empty_data():
    assert fbf_outperforms_bayes([]) == False
