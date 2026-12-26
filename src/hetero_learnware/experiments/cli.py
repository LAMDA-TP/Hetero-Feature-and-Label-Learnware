"""Public command line. Heavy numerical imports happen after parsing arguments."""
import argparse
import json
import os


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="hetero-learnware",
        description="Reproduce heterogeneous learnware experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["prepare", "run"]:
        p = commands.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--dataset", help="select an exact dataset name from the YAML")
        p.add_argument(
            "--user-classes",
            type=int,
            help="select a configured label-task class count",
        )
        p.add_argument("--device", help="cpu or cuda:N; overrides the configuration")
    p = commands.add_parser("summarize")
    p.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "summarize":
            from .results import summarize

            print(json.dumps(summarize(args.run_dir), indent=2))
            return
        from .config import load_configs

        configs = load_configs(
            args.config, args.device, args.dataset, args.user_classes
        )
        c = configs[0]
        for name in [
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ]:
            os.environ[name] = str(c["experiment"]["threads"])
        os.environ.setdefault("MPLBACKEND", "Agg")
        if c["experiment"]["device"] == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from .run import activate, run

        for c in configs:
            paths, device = activate(c)
            if args.command == "prepare":
                from .prepare import prepare

                print(prepare(c, device, paths))
            else:
                print(run(c, paths, device))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
