"""Train DQN / PPO với Stable-Baselines3 (chạy được local và trên SageMaker).

Ví dụ local:
    python src/train.py --algo dqn --env-id CartPole-v1 --total-timesteps 5000 --seed 0
    python src/train.py --algo ppo --env-id CartPole-v1 --total-timesteps 5000 --seed 0

Trên SageMaker, SM_MODEL_DIR (/opt/ml/model) và SM_OUTPUT_DATA_DIR
(/opt/ml/output/data) được dùng tự động nếu có.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

# Render headless (không cần màn hình) cho pygame -> cần cho RecordVideo
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

ALGOS = {"dqn": DQN, "ppo": PPO}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=list(ALGOS), default="dqn")
    p.add_argument("--env-id", default="CartPole-v1")
    p.add_argument("--total-timesteps", type=int, default=5000)
    p.add_argument("--n-envs", type=int, default=1, help="Số môi trường song song (chuẩn bị cho Phase 2-3)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-freq", type=int, default=1000, help="Đánh giá mỗi N timesteps")
    p.add_argument("--n-eval-episodes", type=int, default=5)
    p.add_argument("--video-episodes", type=int, default=2, help="Số episode quay video sau train")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--learning-rate", type=float, default=None, help="Bỏ trống = mặc định của SB3")
    p.add_argument("--output-dir", default="output", help="Thư mục gốc khi chạy local")
    return p.parse_args()


def resolve_dirs(output_dir):
    """Trả về (model_dir, data_dir). Ưu tiên biến môi trường của SageMaker."""
    model_dir = Path(os.environ.get("SM_MODEL_DIR", Path(output_dir) / "model"))
    data_dir = Path(os.environ.get("SM_OUTPUT_DATA_DIR", output_dir))
    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    return model_dir, data_dir


class CsvEvalCallback(EvalCallback):
    """EvalCallback + ghi CSV + in metrics dạng key=value (để CloudWatch regex ở Tuần 3)."""

    def __init__(self, *args, csv_path, tag="", **kwargs):
        super().__init__(*args, **kwargs)
        self.tag = tag
        self.csv_path = Path(csv_path)
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["timesteps", "mean_reward", "std_reward", "mean_ep_length", "elapsed_sec"]
            )
        self._t0 = time.time()

    def _on_step(self) -> bool:
        cont = super()._on_step()
        # EvalCallback vừa chạy đánh giá khi điều kiện này đúng
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            rewards = np.asarray(self.evaluations_results[-1])
            lengths = np.asarray(self.evaluations_length[-1])
            row = [
                self.num_timesteps,
                float(rewards.mean()),
                float(rewards.std()),
                float(lengths.mean()),
                round(time.time() - self._t0, 1),
            ]
            with open(self.csv_path, "a", newline="") as f:
                csv.writer(f).writerow(row)
            print(
                f"[METRIC] {self.tag} timesteps={row[0]} eval_mean_reward={row[1]:.2f} "
                f"eval_std_reward={row[2]:.2f} eval_mean_ep_length={row[3]:.1f}",
                flush=True,
            )
        return cont


def record_video(model, env_id, video_dir, n_episodes, seed):
    """Chạy policy deterministic và quay .mp4."""
    video_dir.mkdir(parents=True, exist_ok=True)
    env = gym.make(env_id, render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(video_dir),
        episode_trigger=lambda ep: True,  # quay mọi episode
        name_prefix=f"{model.__class__.__name__.lower()}-{env_id}",
    )
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        print(f"[VIDEO] episode={ep} reward={total:.1f}", flush=True)
    env.close()  # flush file mp4


def main():
    args = parse_args()
    model_dir, data_dir = resolve_dirs(args.output_dir)
    print(f"[CONFIG] {vars(args)}", flush=True)
    (data_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    if args.n_envs > 1:
        train_env = make_vec_env(
            args.env_id,
            n_envs=args.n_envs,
            seed=args.seed,
            monitor_dir=str(data_dir / "train_monitor"),
        )
    else:
        train_env = Monitor(gym.make(args.env_id), filename=str(data_dir / "train_monitor"))
    eval_env = Monitor(gym.make(args.env_id))
    eval_env.reset(seed=args.seed + 1000)  # đánh giá tái lập được

    if args.algo == "dqn" and not isinstance(train_env.action_space, gym.spaces.Discrete):
        raise SystemExit("DQN chỉ hỗ trợ action space rời rạc. Hãy dùng --algo ppo.")

    kwargs = {"seed": args.seed, "verbose": 1}
    if args.learning_rate is not None:
        kwargs["learning_rate"] = args.learning_rate
    model = ALGOS[args.algo]("MlpPolicy", train_env, **kwargs)

    # Với VecEnv, EvalCallback đếm n_calls theo số lần step() của VecEnv
    eval_freq = max(args.eval_freq // max(args.n_envs, 1), 1)
    callback = CsvEvalCallback(
        eval_env,
        eval_freq=eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        best_model_save_path=str(data_dir / "best_model"),
        log_path=str(data_dir / "eval_npz"),
        csv_path=data_dir / "eval_logs.csv",
        tag=f"algo={args.algo} env={args.env_id} seed={args.seed}",
    )

    model.learn(total_timesteps=args.total_timesteps, callback=callback)

    # Lưu model trước, để lỗi quay video (nếu có) không làm mất kết quả train
    model.save(str(model_dir / "model"))  # -> model.zip
    print(f"[SAVED] {model_dir / 'model.zip'}", flush=True)

    if not args.no_video:
        try:
            record_video(model, args.env_id, data_dir / "videos", args.video_episodes, args.seed)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] Không quay được video: {e}", flush=True)

    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
