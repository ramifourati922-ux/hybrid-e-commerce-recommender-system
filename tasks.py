"""Pipeline entry point: `uv run python tasks.py <stage>` (works the same on Windows, macOS and Linux)."""

from __future__ import annotations

import subprocess
import sys


def sh(*args: str) -> None:
    subprocess.run([sys.executable, "-m", *args], check=True)


def stage(name: str) -> None:
    if name == "download":
        from recsys.data.download import main

        main()
    elif name == "prepare":
        from recsys.data.prepare import main

        main()
    elif name == "embed":
        from recsys.models.embed import main

        main()
    elif name.startswith("tune-"):
        from recsys.pipeline.tune import main as tune

        tune(name.removeprefix("tune-"))
    elif name == "tune":
        for m in ("semantic", "knn", "als", "bpr"):
            stage(f"tune-{m}")
    elif name == "train":
        from recsys.pipeline.train_ranker import main

        main()
    elif name in ("evaluate", "evaluate-llo"):
        from recsys.pipeline.evaluate import main as evaluate

        evaluate("temporal" if name == "evaluate" else "leave_last_out")
    elif name == "index":
        from recsys.pipeline.build import main

        main()
    elif name == "demo":
        from recsys.pipeline.build import demo

        demo()
    elif name == "space":
        from recsys.pipeline.build import space

        space()
    elif name == "search-eval":
        from recsys.pipeline.search_eval import main

        main()
    elif name == "latency":
        from recsys.pipeline.latency import main

        main()
    elif name == "serve":
        sh("uvicorn", "recsys.api.main:app", "--host", "127.0.0.1", "--port", "8000")
    elif name == "app":
        sh("streamlit", "run", "app/streamlit_app.py", "--server.address", "127.0.0.1")
    elif name == "mlflow":
        sh("mlflow", "ui", "--backend-store-uri", "sqlite:///mlflow.db", "--host", "127.0.0.1")
    elif name == "check":
        sh("ruff", "check", ".")
        sh("mypy")
        sh("pytest")
    elif name == "all":
        for s in ALL:
            print(f"\n### {s}", flush=True)
            stage(s)
    else:
        sys.exit(f"unknown stage {name!r}\nstages: {', '.join([*ALL, *OTHER])}")


ALL = [
    "download",
    "prepare",
    "embed",
    "tune",
    "train",
    "evaluate",
    "evaluate-llo",
    "index",
    "search-eval",
    "latency",
    "demo",
    "space",
]
OTHER = ["tune-als", "tune-bpr", "tune-knn", "tune-semantic", "serve", "app", "mlflow", "check"]

if __name__ == "__main__":
    for arg in sys.argv[1:] or ["help"]:
        stage(arg)
