import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
import json
import random

import habitat
import soundspaces # 导入soundspace 引入对于habitat的拓展内容

from ss_qwen.policy import Qwen2VLPolicy
from yacs.config import CfgNode as CN
from ss_qwen.envs.soundspaces_env import make_ssnav_env
from ss_baselines.common.utils import observations_to_image, generate_video


class RandomPolicy:
    def __init__(self):
        self.action_space = {
            "MOVE_FORWARD": 1,
            "TURN_LEFT": 2,
            "TURN_RIGHT": 3
        }

    def get_action(self, obs: dict, info: dict) -> int:
        return random.choice(list(self.action_space.keys()))

def main():
    # 1. 加载配置
    config_path = "ss_qwen/config/avnav_replica.yaml"
    env = make_ssnav_env(config_path)
    print("Environment created successfully.")

    policy = Qwen2VLPolicy()
    print("Policy loaded successfully.")

    random_policy = RandomPolicy()
    logs = []

    # 先运行一个 episode (一个完整的任务)
    print("Starting a new episode...")
    frames = [] # 用于可视化生成视频
    obs = env.reset()
    reward = 0.0
    done = False
    info = {}  # 初始化为空字典


    episode_steps = 0
    ## 随机初始化
    obs = env.reset()
    while episode_steps < 85:
        action = random_policy.get_action(obs, info)
        obs, reward, done, info = env.step(action=action)
        episode_steps += 1
        print(f"Step {episode_steps}: Action taken -> {action}")

    while not done:
        # policy get action
        action = policy.get_action(obs, info)
        print(f"  - Qwen Policy selected action: '{action}'")
        # action_choice = [action for action in list(env.action_space.keys()) if action != 'STOP']
        # action = random.choice(action_choice)

        # 环境执行动作，返回新的观察
        obs, reward, done, info = env.step(action=action)
        frame = observations_to_image(obs, info)
        frames.append(frame)
        episode_steps += 1
        print(f"Step {episode_steps}: Action taken -> {action}")
        print(f"reward={reward}, distance to goal:{info['distance_to_goal']}")
        # na for num of action
        print(f"spl={info['spl']}, na={info['na']}, sna={info['sna']}")

    print(f"Episode finished with {episode_steps} steps")

    # 生成视频
    generate_video( 
        video_option=["disk"],        # 保存到本地
        video_dir="ss_qwen/output/videos",         # 输出路径
        images=frames,
        scene_name=env.current_episode.scene_id.split("/")[-1],
        sound="example_sound",
        sr=16000,
        episode_id=env.current_episode.episode_id,
        checkpoint_idx=0,
        metric_name="distance",
        metric_value=info.get("distance_to_goal", 0.0),
        tb_writer=None,
        fps=1,
        audios=None
    )

if __name__ == "__main__":
    main()
