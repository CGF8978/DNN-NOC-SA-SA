import argparse
import json
import random
from pathlib import Path

from sasa import NeuronGrouperSA


def build_parser():
    parser = argparse.ArgumentParser(
        description="SA-SA Tool: 神经元分组 + NoC映射（模拟退火）"
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="120,84,10",
        help="网络结构，逗号分隔，例如: 120,84,10",
    )
    parser.add_argument("--p", type=int, default=36, help="目标分组数/PE数（必须是完全平方数）")
    parser.add_argument("--delta", type=float, default=1.0, help="负载放宽参数 delta")
    parser.add_argument("--alpha", type=float, default=0.999, help="SA降温系数 alpha")
    parser.add_argument("--t-min", type=float, default=1e-3, help="SA最小温度")
    parser.add_argument("--pruning", type=float, default=0.0, help="剪枝率（0~1）")
    parser.add_argument("--max-iter", type=int, default=5000, help="固定迭代次数")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（可选）")
    parser.add_argument(
        "--skip-mapping",
        action="store_true",
        help="只运行第一步神经元分组，不做NoC映射",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="result.json",
        help="结果输出JSON文件路径",
    )
    return parser


def parse_arch(arch_str):
    return [int(x.strip()) for x in arch_str.split(",") if x.strip()]


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    dnn_arch = parse_arch(args.arch)
    grouper = NeuronGrouperSA(
        dnn_arch=dnn_arch,
        P=args.p,
        delta=args.delta,
        alpha=args.alpha,
        pruning_percentage=args.pruning,
        t_min=args.t_min,
    )

    if args.skip_mapping:
        best_groups, best_weight, grouping_time, initial_groups, initial_weight = grouper.group_neurons(
            max_iterations=args.max_iter
        )
        payload = {
            "config": {
                "arch": dnn_arch,
                "P": args.p,
                "delta": args.delta,
                "alpha": args.alpha,
                "t_min": args.t_min,
                "pruning": args.pruning,
                "max_iter": args.max_iter,
                "seed": args.seed,
                "skip_mapping": True,
            },
            "result": {
                "best_weight": best_weight,
                "grouping_time": grouping_time,
                "initial_weight": initial_weight,
                "best_groups": best_groups,
                "initial_groups": initial_groups,
            },
        }
    else:
        best_groups, best_weight, grouping_time, initial_groups, initial_weight = grouper.group_neurons(
            max_iterations=args.max_iter
        )
        comm_matrix = grouper.generate_comm_matrix(best_groups)
        initial_mapping, initial_cost, best_mapping, best_cost, mapping_time = grouper.map_groups_to_noc(
            best_groups, comm_matrix, max_iterations=args.max_iter
        )
        payload = {
            "config": {
                "arch": dnn_arch,
                "P": args.p,
                "delta": args.delta,
                "alpha": args.alpha,
                "t_min": args.t_min,
                "pruning": args.pruning,
                "max_iter": args.max_iter,
                "seed": args.seed,
                "skip_mapping": False,
            },
            "result": {
                "best_weight": best_weight,
                "best_cost": best_cost,
                "grouping_time": grouping_time,
                "mapping_time": mapping_time,
                "initial_weight": initial_weight,
                "initial_cost": initial_cost,
                "best_groups": best_groups,
                "best_mapping": {str(k): v for k, v in best_mapping.items()},
                "initial_mapping": {str(k): v for k, v in initial_mapping.items()},
                "initial_groups": initial_groups,
            },
        }

    output_path = Path(args.output)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入: {output_path.resolve()}")


if __name__ == "__main__":
    main()
