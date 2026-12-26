"""Short-lived local parser. Exit releases the CPU layout model before inference."""

import gc, json, sys
from pathlib import Path
from pdf2zh.retain_backend import _prepare_local_document
from pdf2zh.retain_quality import atomic_json
from pdf2zh.doclayout import ModelInstance, set_backend


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    set_backend("cpu")
    try:
        result = _prepare_local_document(
            request["source"],
            request["pages"],
            ignore_cache=request["ignore_cache"],
            isolated=False,
        )
        atomic_json(Path(sys.argv[2]), {"result": result})
    finally:
        ModelInstance.value = None
        gc.collect()


if __name__ == "__main__":
    main()
