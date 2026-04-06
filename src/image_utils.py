import fcntl
import json
import os
import pathlib
import time


def generate_short_filename() -> str:
    """
    Generates a unique filename component based on millisecond timestamp and process ID,
    both converted to hexadecimal and joined by an underscore.
    """
    ms_timestamp_val = int(time.time() * 1000)
    ms_timestamp_hex = format(ms_timestamp_val, "x")

    pid_val = os.getpid()
    pid_hex = format(pid_val, "x")

    return f"{pid_hex}_{ms_timestamp_hex}"


def append_metadata(metadata_dict: dict, metadata_filepath: pathlib.Path) -> None:
    """
    Appends a metadata dictionary as a JSON line to the specified file
    """
    with open(metadata_filepath, "a") as f:
        line_to_write = json.dumps(metadata_dict) + "\n"
        f.write(line_to_write)


def read_metadata(metadata_filepath: str) -> list[dict]:
    """
    Reads all JSON Lines from the specified file and returns them as a list of dicts.
    """
    with open(metadata_filepath, "r") as f:
        all_metadata = [json.loads(line.strip()) for line in f if line.strip()]
    return all_metadata
