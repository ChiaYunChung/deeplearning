import os
import argparse
from typing import Tuple
import numpy as np
from custom_policy import CustomPPO
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio
from wrappers import make_base_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
def evaluate_policy(model: CustomPPO, game: str, state: str, n_episodes: int, max_steps: int):
    env = make_base_env(game, state)
    returns = []
    for _ in range(n_episodes):
        obs, info = env.reset()
        done = False
        ep_ret = 0.0
        steps = 0

        # 用來暫存最後一幀的資訊
        final_info = {}

        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)
            done = terminated or truncated
            steps += 1

            r = reward
            d = terminated or truncated
            current_info = info
            # 隨時更新 final_info，確保死掉前最後一刻的數據被保留
            final_info = current_info

        returns.append(ep_ret)

        x_pos = final_info.get('x_pos', 0)
        score = final_info.get('score', 0)
        coins = final_info.get('coins', 0)
        
        # 套用你的公式
        real_metric = (0.01 * x_pos) + (0.1 * score) + (1.0 * coins)
        
        print(f"   └─ Real Metric: {real_metric:.4f} (X:{x_pos} Score:{score} Coins:{coins})")

    env.close()
    mean_ret = float(np.mean(returns)) if returns else 0.0
    best_ret = float(np.max(returns)) if returns else 0.0
    return mean_ret, best_ret, real_metric

# def evaluate_policy(model, game: str, state: str, n_episodes: int, max_steps: int):
#     # --- 🔥 重點修改 1: 建立環境並加上 VecFrameStack ---
#     # 1. 先建立基礎環境
#     def _make_env():
#         return make_base_env(game, state)
    
#     # 2. 包裝成 DummyVecEnv (即使只有 1 個環境也要包，才能用 VecFrameStack)
#     env = DummyVecEnv([_make_env])
    
#     # 3. 加上堆疊 (跟你訓練時一樣 Stack=4)
#     # channels_order='first' 是為了保險起見，確保 Channel 在前面
#     env = VecFrameStack(env, n_stack=4, channels_order='first') 

#     returns = []

#     for i in range(n_episodes):
#         # VecEnv 的 reset 不需要接收 info，且 obs 會自動幫你加 batch dimension
#         obs = env.reset()
        
#         done = False
#         ep_ret = 0.0
#         steps = 0
        
#         # 用來記錄這一局的數據
#         final_x = 0
#         final_score = 0
#         final_coins = 0

#         while not done and steps < max_steps:
#             # model.predict 會自動處理 VecEnv 的格式
#             action, _ = model.predict(obs, deterministic=True)
            
#             # --- 🔥 重點修改 2: VecEnv 的 step 回傳格式不同 ---
#             # VecEnv 回傳: obs, rewards, dones, infos (都是陣列)
#             obs, rewards, dones, infos = env.step(action)
            
#             # 取出第一個環境的數據 (因為我們只跑 1 個環境)
#             reward = rewards[0]
#             done = dones[0]
#             info = infos[0] # info 裡面有我們要的 x_pos 等資訊

#             ep_ret += float(reward)
#             steps += 1
            
#             # 更新最後的狀態紀錄 (如果有 info 的話)
#             if info:
#                 final_x = info.get('x_pos', final_x)
#                 final_score = info.get('score', final_score)
#                 final_coins = info.get('coins', final_coins)

#         returns.append(ep_ret)
        
#         # 計算你的 Real Metric
#         real_metric = (0.01 * final_x) + (0.1 * final_score) + (1.0 * final_coins)
        
#         print(f"Episode {i+1}: Reward={ep_ret:.2f}")
#         print(f"   └─ Real Metric: {real_metric:.4f} (X:{final_x} Score:{final_score} Coins:{final_coins})")

#     env.close()
    
#     mean_ret = float(np.mean(returns)) if returns else 0.0
#     best_ret = float(np.max(returns)) if returns else 0.0
    
#     return mean_ret, best_ret

def _format_info(info: dict, max_len: int = 120) -> str:
    if not isinstance(info, dict) or not info:
        return "{}"
    parts = []
    total_len = 0
    for key, value in info.items():
        fragment = f"{key}={value}"
        if total_len + len(fragment) > max_len:
            parts.append("...")
            break
        parts.append(fragment)
        total_len += len(fragment) + 2
    return "{" + ", ".join(parts) + "}"


def _annotate_frame(frame: np.ndarray, cumulative_reward: float, last_reward: float, info: dict, font: ImageFont.ImageFont) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    info_str = _format_info(info)
    lines = [
        f"reward={last_reward:.3f}",
        f"cum_reward={cumulative_reward:.3f}",
        f"info: {info_str}",
    ]
    padding = 4
    bbox_sample = draw.textbbox((0, 0), "Ag", font=font)
    line_height = bbox_sample[3] - bbox_sample[1]
    line_widths = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_widths.append(bbox[2] - bbox[0])
    box_width = max(line_widths) + padding * 2
    box_height = line_height * len(lines) + padding * (len(lines) + 1)
    draw.rectangle([0, 0, box_width, box_height], fill=(0, 0, 0, 200))
    y = padding
    for line in lines:
        draw.text((padding, y), line, fill=(255, 255, 255), font=font)
        y += line_height + padding
    return np.array(img)


def record_video(model: CustomPPO, game: str, state: str, out_dir: str, video_len: int, prefix: str):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{prefix}.mp4")

    env = make_base_env(game, state)
    fps = env.metadata.get("render_fps", 60)
    writer = imageio.get_writer(out_path, fps=fps)
    font = ImageFont.load_default()

    obs, info = env.reset()
    cumulative_reward = 0.0
    for _ in range(video_len):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        frame = env.render()
        if frame is None:
            continue
        cumulative_reward += float(reward)
        annotated = _annotate_frame(frame, cumulative_reward, float(reward), info, font)
        writer.append_data(annotated)
        if terminated or truncated:
            obs, info = env.reset()
            cumulative_reward = 0.0

    writer.close()
    env.close()
    print(f"Saved video to {out_path}")

# def record_video(model: CustomPPO, game: str, state: str, out_dir: str, video_len: int, prefix: str):
#     os.makedirs(out_dir, exist_ok=True)
#     out_path = os.path.join(out_dir, f"{prefix}.mp4")

#     # --- 🔥 重點修改 1: 建立環境並加上堆疊 (VecFrameStack) ---
#     def _make_env():
#         # 建立基礎環境 (這裡要確保 render_mode 正確，通常 make_base_env 會處理)
#         return make_base_env(game, state)

#     # 1. 包裝成 DummyVecEnv
#     env = DummyVecEnv([_make_env])
    
#     # 2. 加上堆疊 (跟你訓練時一樣 Stack=4)
#     # channels_order='first' 確保 Channel 在前面 (12, 224, 224)
#     env = VecFrameStack(env, n_stack=4, channels_order='first')

#     # 取得 FPS (從原始環境拿)
#     fps = env.envs[0].metadata.get("render_fps", 60)
#     writer = imageio.get_writer(out_path, fps=fps)
#     font = ImageFont.load_default()

#     # VecEnv 的 reset 只回傳 obs
#     obs = env.reset()
    
#     cumulative_reward = 0.0
    
#     print(f"Start recording video: {out_path} ...")

#     for _ in range(video_len):
#         # 預測動作
#         action, _ = model.predict(obs, deterministic=True)
        
#         # --- 🔥 重點修改 2: VecEnv 的 step 回傳格式不同 ---
#         # VecEnv 回傳: obs, rewards, dones, infos (都是 List)
#         obs, rewards, dones, infos = env.step(action)
        
#         # 取出單一環境的數值
#         reward = rewards[0]
#         done = dones[0]
#         info = infos[0]

#         # --- 🔥 重點修改 3: 取得畫面 ---
#         # 因為包了 DummyVecEnv，直接呼叫內層環境的 render 比較保險
#         frame = env.envs[0].render()
        
#         if frame is None:
#             continue

#         cumulative_reward += float(reward)
        
#         # 呼叫你的標註函式 (info 已經拿到了)
#         annotated = _annotate_frame(frame, cumulative_reward, float(reward), info, font)
#         writer.append_data(annotated)

#         # VecEnv 會自動 reset，但我們為了計分，手動重置分數
#         if done:
#             cumulative_reward = 0.0
#             # 注意：不需要手動 call env.reset()，VecEnv 已經自動做完了

#     writer.close()
#     env.close()
#     print(f"Saved video to {out_path}")