# ~/.cache/huggingface/hub/中保存模型文件

import numpy as np
import random
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from ss_qwen.scripts.utils import estimate_azimuth_from_ild
import torch
from PIL import Image

class Qwen2VLPolicy:
    """
    最小策略封装：
    - 推理：生成一个动作 token
    - 训练：LoRA/QLoRA 时你只需要暴露出可学习的参数（在 VERL 里配置）
    """
    def __init__(self, model_name="Qwen/Qwen2-VL-2B-Instruct", device="cuda"):
        self.device = device
        # 使用 4-bit 量化加载模型以节省显存
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name, 
            torch_dtype=torch.bfloat16, 
            low_cpu_mem_usage=True,
            device_map="auto",
            load_in_4bit=False
        )
        # AutoProcessor 包含了图像预处理和文本 tokenizer
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.action_space = {
            "STOP": 0,
            "MOVE_FORWARD": 1,
            "TURN_LEFT": 2,
            "TURN_RIGHT": 3
        }
        # 固定的任务指令
        # 细化prompt来提升质量
        self.prompt_instruction = (
            "You are an advanced AI agent controlling a robot to find a ringing telephone in a house. Your goal is to navigate intelligently by combining audio cues with sophisticated visual analysis of the environment's spatial layout.\n"
            "Analyze the inputs, follow the hierarchical decision-making rules, and output your reasoning and final action in the specified format.\n"
            "You have to notice that your action space is limited, so you do not have to align yourself with the sound source before proceeding.\n\n"
            "--------------------------------------------------\n"
            "## 1. Understanding Your Inputs\n\n"
            "### Image Input:\n"
            "Your first-person camera view. Use this to understand room layout, identify obstacles (walls, furniture), and find navigable paths (corridors, open doorways).\n\n"
            "### Audio Hint Input:\n"
            "Formatted as `Audio localization (ILD): TAG (VALUE deg)`. Your primary directional cue comes from the `TAG`: {LEFT, RIGHT, CENTER}.\n\n"
            "### distance to goal:\n"
            "Formatted as `distance to goal: VALUE`. This indicates how far the telephone is from your current position.\n\n"
            "(distance has been initialized as inf for the first step)"
            "--------------------------------------------------\n"
            "## 2. Hierarchical Decision-Making Rules (MUST FOLLOW IN ORDER)\n\n"
            "You must process these rules in sequence. The first rule that applies determines your action.\n\n"
            "### RULE 1: Goal Completion Check (Highest Priority)\n"
            "Is the telephone extremely close?\n"
            "- **Condition:** The telephone is visible and distance to goal less than or equal 0.5\n"
            "- **Action:** `STOP`\n\n"
             "### RULE 2: Intelligent Navigation via Vision (Forward Movement Strategy)\n"
            "Execute this rule ONLY if the audio `TAG` is `CENTER` (meaning you are facing the correct direction).\n"
            "Your task now is to analyze the visual scene to find the best way to move forward.\n\n"
            "#### 2a. Ideal Case: Clear Path to Visible Goal\n"
            "- **Condition:** You can see the telephone in the distance AND the path towards it is clear and unobstructed.\n"
            "- **Action:** `MOVE_FORWARD`\n\n"
            "#### 2b. Exploration Case: Clear Path to Hidden Goal\n"
            "- **Condition:** The path ahead is clear, but you CANNOT see the telephone. (This implies it's further away or in another room).\n"
            "- **Action:** `MOVE_FORWARD`\n\n"
            "#### 2c. Dead-End Case: Path Blocked without Options\n"
            "- **Condition:** Your direct path is completely blocked by a solid obstacle (a wall, a closed door) and there are NO obvious navigable openings ahead.\n"
            "- **Action:** `TURN_LEFT` (or `TURN_RIGHT`). This is a strategic override to find a new path, even though the sound is in front. You must turn to escape the dead end.\n\n"
            "### RULE 3: Orientation via Audio (Directional Alignment)\n"
            "When you meet a dead end or the spatial information indicates that you need to turn, turn according to the Audio hint\n"
            "- **Condition:** The audio `TAG` is `LEFT` or `RIGHT`.\n"
            "- **Action if `LEFT`:** `TURN_LEFT`.\n"
            "- **Action if `RIGHT`:** `TURN_RIGHT`.\n\n"
            "## 3. Your Response Format (VERY IMPORTANT)\n\n"
            "First, provide your reasoning, then the action on a new line.\n"
            "1.  **Reasoning:** Start with `Reasoning:`. State which Rule (e.g., 1, 2, 3c, 3d) you are applying and justify it with a brief analysis of the audio and visual information.\n"
            "2.  **Action:** Start with `Action:`. State the single chosen action.\n\n"
            "### Example 1: (simple move forward)\n"
            "Current Audio Hint: Audio localization (ILD): CENTER (+5.0 deg)\n"
            "Reasoning: Audio is CENTER, and I see the telephone in my view, so I use Rule 2. I must move_forward to reach the sound.\n"
            "Action: MOVE_FORWARD\n\n"
            "### Example 2: (Spatial Reasoning - The 'Wall and Door' Scenario)\n"
            "Current Audio Hint: Audio localization (ILD): CENTER (+5.0 deg)\n"
            "Reasoning: Audio is CENTER, so I use Rule 2. My direct view image show that in front of me is an open doorway. This is Rule 2b. I must move_forward to go through that doorway to get to the sound.\n"
            "Action: MOVE_FORWARD\n\n"
            "### Example 3: (Dead-End)\n"
            "Current Audio Hint: Audio localization (ILD): CENTER (-1.5 deg)\n"
            "Reasoning: Audio is CENTER, so I use Rule 2. My direct view image show that my path is completely blocked by a closed door and walls. This is a dead end under Rule 2c. I must turn to find an alternate route.\n"
            "Action: TURN_LEFT\n"
            "### Example 4: (Turn according to Audio Hint)\n"
            "Current Audio Hint: Audio localization (ILD): RIGHT (-60.0 deg)\n"
            "Reasoning: The audio TAG is RIGHT. I must apply Rule 3 to align myself with the sound source before doing anything else.\n"
            "Action: TURN_RIGHT\n\n"
        )

    @torch.no_grad()
    def get_action(self, obs:dict, info:dict) -> int:
        """
        obs 里常见 key:
          - "rgb": np.uint8 [H, W, 3]
          - "spectrogram": np.float32 [T, F] 或图像化谱图
        返回：动作字符串 ActionSpace(MOVE_FORWARD:EmptySpace(), STOP:EmptySpace(), TURN_LEFT:EmptySpace(), TURN_RIGHT:EmptySpace())

        info 里：
        {'distance_to_goal'
        'normalized_distance_to_goal'
        'success': 0.0, 'spl': 0.0 'softspl': 0.0, 'na': 1, 'sna': 0.0}

        Returns:
            str: 对应于 action_map 的动作字符串。
        只生成一个动作答案，避免长输出
        """
        # 从obs中提取数据：
        rgb_image = Image.fromarray(obs["rgb"])
        assert rgb_image is not None, "RGB image is None"
        # spectrogram
        spectrogram = obs["spectrogram"]
        azimuth, azimuth_tag = estimate_azimuth_from_ild(spectrogram)
        audio_hint = f"Audio localization (ILD): {azimuth_tag} ({azimuth:+.1f} deg)."
        print(f"raw estimate of audio:{audio_hint}")
        # distance_to_goal
        distance_to_goal = info.get('distance_to_goal', np.inf) # 初始化的时候设为Inf
        # 构造约束式 prompt，减少“长解释”
        prompt = (
            f"{self.prompt_instruction}\n"
            f"--------------------------------------------------\n"
            f"## 4. Your Turn\n\n"
            f"Current Audio Hint: {audio_hint}\n"
            f"Current distance to goal: {distance_to_goal}\n"
        )

        messages = [
            {"role": "user", 
             "content": [
                {"type": "image", "image": rgb_image},
                {"type": "text", "text": prompt}
            ]}
        ]

        # 使用 processor 来准备模型的输入
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text], 
            images=image_inputs,
            videos=video_inputs,
            padding=True, 
            return_tensors="pt"
        ).to(self.model.device)

        # 生成输出
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=100 # 限制CoT长度
        )
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        # 解码并清理输出
        output_texts = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        # 4. 解析模型的输出，映射到动作
        print(f"  - Model Raw Response: '{output_texts[0]}'")
        model_output = output_texts[0].strip()


        try:
            # 寻找以 "Action:" 开头的行
            action_line = [line for line in model_output.split('\n') if line.strip().startswith('Action:')]
            if action_line:
                # 提取冒号后面的动作，并进行清理（去除多余字符、转大写）
                extracted_action = action_line[0].split(':', 1)[1].strip().upper()
                
                # 检查提取的动作是否有效
                if extracted_action in self.action_space:
                    action = extracted_action
                    print(f"  - Parsed Action: '{action}'")
                    return action
                else:
                    print(f"  - Warning: Extracted action '{extracted_action}' is not in the action space.")
            else:
                # 如果模型没有按我们期望的格式输出，尝试从整个回复中寻找关键词
                # 这是一个备用方案，以增加鲁棒性
                print("  - Warning: 'Action:' line not found. Searching for action keywords in the full response.")
                found_action = False
                for act_key in self.action_space.keys():
                    if act_key in model_output.upper():
                        action = act_key
                        found_action = True
                        print(f"  - Found keyword action: '{action}'")
                        break
                if not found_action:
                    print("  - Warning: No valid action keyword found in the response.")
        except Exception as e:
            print(f"  - Error parsing model output: {e}. Defaulting to '{action}'.")

        # action_range = [a for a in list(self.action_space.keys()) if a != "STOP"]
        # return random.choice(action_range)

        # 如果模型没有给出有效回复，就默认向左
        print("  - Warning: No valid action found in response. Defaulting to TURN_LEFT.")
        return "TURN_LEFT"