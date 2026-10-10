"""Atomic artifact writes with bounded retries for Windows sync-folder locks."""
import os
import time
from src.training.kovasznay_v2_publication import atomic_json as native_atomic_json


def replace(source, destination):
    for attempt in range(6):
        try:
            os.replace(source,destination)
            return
        except PermissionError:
            if attempt==5:raise
            time.sleep(.02*2**attempt)


def atomic_json(path,value):
    for attempt in range(6):
        try:
            return native_atomic_json(path,value)
        except PermissionError:
            if attempt==5:raise
            time.sleep(.02*2**attempt)
