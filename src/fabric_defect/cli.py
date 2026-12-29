"""命令行入口：生成演示数据、训练和评估。"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import __version__
from .config import ConfigError
from .data import DataFormatError
from .pipeline import evaluate_model, train_from_config
from .synthetic import generate_demo_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fabric-defect",
        description="工业表面缺陷 / 织物瑕疵二分类基线。",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser(
        "make-demo-data",
        help="生成合成演示图像和 manifest CSV",
    )
    demo.add_argument("--output-dir", default="data/raw/demo")
    demo.add_argument("--train-per-class", type=int, default=24)
    demo.add_argument("--val-per-class", type=int, default=8)
    demo.add_argument("--test-per-class", type=int, default=8)
    demo.add_argument("--image-size", type=int, default=64)
    demo.add_argument("--seed", type=int, default=42)

    train = subparsers.add_parser("train", help="按 YAML 配置训练并只评估验证集")
    train.add_argument("--config", default="configs/demo.yaml")
    train.add_argument("--output", default="outputs/demo")

    evaluate = subparsers.add_parser(
        "evaluate",
        help="在清单上评估模型；未指定 --manifest 时使用配置中的 test_manifest",
    )
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--manifest")
    evaluate.add_argument("--image-dir")
    evaluate.add_argument("--output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "make-demo-data":
            result = generate_demo_dataset(
                args.output_dir,
                train_per_class=args.train_per_class,
                val_per_class=args.val_per_class,
                test_per_class=args.test_per_class,
                image_size=args.image_size,
                seed=args.seed,
            )
        elif args.command == "train":
            result = train_from_config(args.config, args.output)
        elif args.command == "evaluate":
            result = evaluate_model(
                args.model,
                manifest_path=args.manifest,
                image_dir=args.image_dir,
                output_path=args.output,
            )
        else:  # argparse 的 required=True 已保证这里不可达。
            raise ValueError(f"未知命令：{args.command}")
    except (ConfigError, DataFormatError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
