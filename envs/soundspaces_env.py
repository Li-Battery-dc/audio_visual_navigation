# envs/sound_spaces_env.py
from habitat.datasets import make_dataset
from yacs.config import CfgNode as CN

# 从 ss_baselines 中导入 config loader 与 env wrapper
#    （issue 示例和 run.py 都采用类似的导入）
from ss_baselines.av_nav.config.default import get_config  # 或者 from ss_baselines.av_nav.config import get_config
from ss_baselines.common.environments import AudioNavRLEnv

def make_ssnav_env(exp_config_or_cfg, run_type="eval"):
    """
    exp_config_or_cfg: str (path to ss_baselines exp-config yaml)
                        or a already-loaded yacs CfgNode
    returns: 一个可用于训练/评估的 RL env（AudioNavRLEnv 实例）
    """
    # 如果传入 path 则解析并加载 yacs config
    if isinstance(exp_config_or_cfg, str):
        cfg_path = exp_config_or_cfg
        config = get_config(cfg_path, run_type=run_type)
    else:
        config = exp_config_or_cfg

    # # 某些情形下 cfg 里可能缺少 ENVIRONMENT.ITERATOR_OPTIONS（habitat 期望），这里做保护性填充
    # cfg.defrost()
    # if not hasattr(cfg, "ENVIRONMENT") or not hasattr(cfg.ENVIRONMENT, "ITERATOR_OPTIONS"):
    #     cfg.ENVIRONMENT = cfg.get("ENVIRONMENT", CN())
    #     cfg.ENVIRONMENT.ITERATOR_OPTIONS = CN()
    #     cfg.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
    #     cfg.ENVIRONMENT.ITERATOR_OPTIONS.CYCLE = True
    #     cfg.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = 0
    # cfg.freeze()

    # 用 habitat 的 make_dataset 创建 dataset（run.py / issue 里的做法）
    dataset = make_dataset(id_dataset=config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)

    # 使用 ss_baselines 的 RL env wrapper（AudioNavRLEnv）
    env = AudioNavRLEnv(config=config, dataset=dataset)
    return env

if __name__ == "__main__":
    config_path = "ss_qwen/config/avnav_replica.yaml"
    env = make_ssnav_env(config_path)
    print("Environment created successfully.")
    print(env.action_space)
    obs = env.reset()
    print("Initial observation:", obs.keys())
    obs, reward, done, info = env.step(action=1)
    rgb = obs["rgb"]

