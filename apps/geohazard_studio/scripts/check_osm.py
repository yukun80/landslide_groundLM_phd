import json

from backend.core.adapters import from_list
from backend.core.osm_gis_engine import facts, fetch

for s in from_list("mm-dataset", "train", [0, 2]):
    response = fetch(s)
    print(s.key, json.dumps(response), flush=True)
    if response["status"] != "offline":
        print(fetch(s), facts(s).geo, flush=True)
