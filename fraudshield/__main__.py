"""One entry point for the whole project:   python -m fraudshield <command>"""
import argparse
import importlib
import sys

COMMANDS = {
    "train": ("fraudshield.pipeline", "main study: baselines, ablations, checks, retraining, SHAP"),
    "check": ("fraudshield.research.rigour", "signal audit, imbalance-aware metrics, seed and significance tests"),
    "experiments": ("fraudshield.research.experiments", "EDA, imbalance x model grid, tuning, selection, ablations, label delay"),
    "gnn": ("fraudshield.research.gnn", "graph convolutional network on the payment graph"),
    "early-stopping": ("fraudshield.research.early_stopping", "check of the LightGBM early-stopping setting"),
    "export": ("fraudshield.app.export", "save the model used by the dashboard"),
    "dashboard": ("fraudshield.app.dashboard", "build outputs/dashboard.html"),
}
ALL = ("train", "check", "experiments", "gnn", "export", "dashboard")


def main(argv=None):
    listing = "\n".join(f"  {name:15s} {text}" for name, (_, text) in COMMANDS.items())
    parser = argparse.ArgumentParser(prog="python -m fraudshield", formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=f"commands:\n{listing}\n  {'all':15s} {' -> '.join(ALL)}")
    parser.add_argument("command", choices=[*COMMANDS, "all"])
    parser.add_argument("stages", nargs="*", help="for `experiments`: eda grid tune select ablation delay")
    args = parser.parse_args(argv)
    if args.stages and args.command != "experiments":
        parser.error("stages only apply to `experiments`")
    for name in (ALL if args.command == "all" else (args.command,)):
        module = importlib.import_module(COMMANDS[name][0])
        module.main(args.stages) if name == "experiments" else module.main()


if __name__ == "__main__":
    sys.exit(main())
