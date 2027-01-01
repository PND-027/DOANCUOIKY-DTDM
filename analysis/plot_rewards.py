"""Vẽ reward curves DQN vs PPO theo timesteps và wall-clock time.

    pip install matplotlib
    python infra/download_results.py --job-name <JOB>   # tải đủ 4 job trước
    python analysis/plot_rewards.py

Đọc results/<job>/data/**/eval_logs.csv, ghi docs/evidence/week4_reward_curves.png
và in bảng tóm tắt sample efficiency.
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENVS = {"CartPole-v1": 475, "Acrobot-v1": -100}  # reward_threshold của Gymnasium
STYLE = {"dqn": ("#d95f02", "o"), "ppo": ("#1b9e77", "s")}
JOB_RE = re.compile(r"^rl-(dqn|ppo)-(cartpole|acrobot)-v1-s(\d+)-(\d{4}-\d{6})$")


def load_runs(results_dir, seed):
    """Mỗi (algo, env) lấy job có nhiều timesteps nhất, nếu bằng nhau lấy job mới nhất."""
    best = {}
    for path in Path(results_dir).glob("*/data/**/eval_logs.csv"):
        job = path.relative_to(results_dir).parts[0]
        m = JOB_RE.match(job)
        if not m or int(m[3]) != seed:
            continue
        with open(path, newline="") as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        if not rows:
            continue
        env = "CartPole-v1" if m[2] == "cartpole" else "Acrobot-v1"
        rank = (rows[-1]["timesteps"], m[4])
        if (m[1], env) not in best or rank > best[(m[1], env)][0]:
            best[(m[1], env)] = (rank, job, rows)
    return {k: (v[1], v[2]) for k, v in best.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/evidence/week4_reward_curves.png")
    a = ap.parse_args()

    runs = load_runs(a.results, a.seed)
    missing = [(al, e) for e in ENVS for al in STYLE if (al, e) not in runs]
    if missing:
        raise SystemExit(f"Thiếu eval_logs.csv cho: {missing}")

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    axes_x = [("timesteps", "Timesteps", "Sample Efficiency"),
              ("elapsed_sec", "Wall-clock time (s)", "Time Efficiency")]
    for row, (key, xlabel, title) in enumerate(axes_x):
        for col, (env, threshold) in enumerate(ENVS.items()):
            ax = axes[row][col]
            for algo, (color, marker) in STYLE.items():
                data = runs[(algo, env)][1]
                x = [r[key] for r in data]
                y = [r["mean_reward"] for r in data]
                s = [r["std_reward"] for r in data]
                ax.plot(x, y, color=color, marker=marker, lw=2,
                        label=f"{algo.upper()} (best={max(y):.1f})")
                ax.fill_between(x, [i - j for i, j in zip(y, s)],
                                [i + j for i, j in zip(y, s)], color=color, alpha=0.15)
            ax.axhline(threshold, ls="--", color="#555", label=f"Threshold ({threshold})")
            ax.set(title=f"{env} - {title}", xlabel=xlabel,
                   ylabel="Eval mean reward (± std)")
            ax.grid(ls=":", alpha=0.6)
            ax.legend()
    fig.suptitle("DQN vs PPO on SageMaker (ml.c5.xlarge, 1 seed)", fontweight="bold")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"[OK] {a.out}\n")

    print("| Env | Algo | Cuối | Tốt nhất | Trung bình các lần eval | Bước đầu tiên đạt ngưỡng | Giây | Job |")
    print("|---|---|---|---|---|---|---|---|")
    for env, threshold in ENVS.items():
        for algo in STYLE:
            job, data = runs[(algo, env)]
            y = [r["mean_reward"] for r in data]
            hit = next((r for r in data if r["mean_reward"] >= threshold), None)
            steps = f"{hit['timesteps']:.0f}" if hit else "chưa đạt"
            secs = f"{hit['elapsed_sec']:.1f}" if hit else "-"
            print(f"| {env} | {algo.upper()} | {y[-1]:.2f} | {max(y):.2f} "
                  f"| {sum(y) / len(y):.2f} | {steps} | {secs} | {job} |")


if __name__ == "__main__":
    main()
