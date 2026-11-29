import json, sys
sys.path.insert(0, "src")
from recsysals.core import evaluate
print(json.dumps({"synthetic_ratings_als": evaluate()}, indent=2))
