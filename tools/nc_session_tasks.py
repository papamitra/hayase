"""Print six synthetic tasks for NC_TASKS in the GB10 nc_session_speed test."""
import argparse
import json
import random

from session_bench import SYSTEM, TASKS


def tasks(ds=False):
    # In DS mode nc_session_speed sizes these records with the NC tokenizer.
    # The short mode leaves room for 480 outputs within 2048 tokens.
    for turn, rows in enumerate([1000] * 6 if ds else [85, 4, 10, 10, 4, 2]):
        rng = random.Random(1214 + turn)
        text = (SYSTEM + "\n" if not turn else "") + "Shipment import records (CSV)\nid,site,quantity\n"
        for i in range(rows):
            value = rng.randrange(1, 200)
            site = rng.choice(["Osaka", "Tokyo", "Berlin", "Paris", "Perth", "Seoul"])
            if turn == 3:
                text += f"FAIL duplicate id {i}: expected {value}, got {2*value} at {site}\n"
            else:
                text += f"{i-int(i%19==18)},{site},{-value if i%23==0 else value}\n"
        yield text + "\n\n" + TASKS[turn]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ds", action="store_true",
        help="Use with NC_DS_BENCH=1 for DS-length tasks (greedy, no HTTP).",
    )
    print(json.dumps(list(tasks(parser.parse_args().ds))))
