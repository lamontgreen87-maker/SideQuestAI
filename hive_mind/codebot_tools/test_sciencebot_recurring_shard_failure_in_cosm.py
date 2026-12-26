import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import math
from sciencebot_recurring_shard_failure_in_cosm import load_gwtc_catalog

def test_load_gwtc_catalog():
    catalog = load_gwtc_catalog()
    assert len(catalog) == 3, "Catalog length mismatch"
    for e in catalog:
        assert isinstance(e.get('redshift'), (int, float)) or math.isnan(e['redshift'])
        assert isinstance(e.get('luminosity_distance'), (int, float)) or e['luminosity_distance'] is None

if __name__ == '__main__':
    test_load_gwtc_catalog()
