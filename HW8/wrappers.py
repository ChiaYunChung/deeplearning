import numpy as np
import gymnasium as gym
import torchvision.transforms as T
from gymnasium.wrappers import FrameStackObservation
import cv2

# 要改
# class PreprocessObsWrapper(gym.ObservationWrapper):
#     """Fixed preprocessing: resize to 224, normalize to [-1,1], output CHW float32."""

#     def __init__(self, env):
#         super().__init__(env)
#         obs_space = env.observation_space
#         if not isinstance(obs_space, gym.spaces.Box):
#             raise TypeError("PreprocessObsWrapper requires a Box observation space")
#         self.resize_shape = (224, 224)
#         c = obs_space.shape[2]
#         low = np.full((c, 224, 224), -1.0, dtype=np.float32)
#         high = np.full((c, 224, 224), 1.0, dtype=np.float32)
#         self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

#         transforms = []
#         transforms.append(T.ToTensor())  # -> float CHW in [0,1]
#         transforms.append(T.Resize(self.resize_shape, antialias=True))
#         transforms.append(T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
#         transforms.append(T.Lambda(lambda x: x.numpy()))
#         self.pipeline = T.Compose(transforms)

#     def observation(self, observation):
#         return self.pipeline(observation)
# class PreprocessObsWrapper(gym.ObservationWrapper):
#     """
#     Optimized preprocessing using OpenCV (Fast!)
#     Resize to 224x224, Normalize to [-1, 1], Output CHW float32
#     """

#     def __init__(self, env):
#         super().__init__(env)
#         obs_space = env.observation_space
        
#         # 定義輸出的空間形狀 (Channels, Height, Width)
#         # 假設原本是 RGB (3 channels)
#         c = 3 
#         if len(obs_space.shape) == 3:
#             c = obs_space.shape[2]
            
#         self.resize_shape = (84, 84)
        
#         # 設定新的 Observation Space
#         low = np.full((c, 84, 84), -1.0, dtype=np.float32)
#         high = np.full((c, 84, 84), 1.0, dtype=np.float32)
#         self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

#     def observation(self, obs):
#         # 1. Resize (使用 OpenCV，速度極快)
#         # INTER_AREA 適合縮小圖片，INTER_LINEAR 速度最快
#         resized = cv2.resize(obs, self.resize_shape, interpolation=cv2.INTER_AREA)

#         # 2. Normalize & Format Change
#         # 目標: [0, 255] uint8 -> [-1, 1] float32
#         # 公式: (x / 255.0 - 0.5) / 0.5  ==>  (x / 127.5) - 1.0
        
#         # 先轉 float32 並運算 (利用 Numpy 的向量化運算)
#         normalized = (resized.astype(np.float32) / 127.5) - 1.0

#         # 3. HWC -> CHW (Transpose)
#         # PyTorch 模型喜歡 Channel First (3, 224, 224)
#         # OpenAI Gym/Retro 預設是 Channel Last (224, 224, 3)
#         obs_chw = np.transpose(normalized, (2, 0, 1))

#         return obs_chw
# 灰階版
class PreprocessObsWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        
        # --- 修改 1: 強制設定 Channel 為 1 ---
        c = 1 
        self.resize_shape = (84, 84)
        
        # 設定新的 Observation Space (1, 84, 84)
        low = np.full((c, 84, 84), -1.0, dtype=np.float32)
        high = np.full((c, 84, 84), 1.0, dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, obs):
        # --- 修改 2: 加入轉灰階指令 ---
        # 轉成灰階 (這會把 (H, W, 3) 變成 (H, W))
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        
        # Resize
        resized = cv2.resize(gray, self.resize_shape, interpolation=cv2.INTER_AREA)

        # Normalize
        normalized = (resized.astype(np.float32) / 127.5) - 1.0
        
        # --- 修改 3: 增加維度 ---
        # 因為灰階圖只有 (H, W)，但 PyTorch 需要 (Channel, H, W)
        # 所以我們手動增加一個維度 (expand_dims)
        # 結果變成 (1, 84, 84)
        obs_chw = np.expand_dims(normalized, axis=0)

        return obs_chw



class DiscreteActionWrapper(gym.ActionWrapper):
    """
    change action space from MultiBinary to Discrete with predefined button combos
    """
    def __init__(self, env, combos):
        super().__init__(env)


        if not hasattr(env.unwrapped, "buttons"):
            raise ValueError("unsupported env, must have 'buttons' attribute")

        self.buttons = list(env.unwrapped.buttons)  # e.g. ['B','Y','SELECT',...]
        self.button_to_idx = {b: i for i, b in enumerate(self.buttons)}

        # Get combos
        self.combos = combos
        self.action_space = gym.spaces.Discrete(len(combos))

        self._mapped = []
        n = env.action_space.n  # MultiBinary(n)
        for keys in combos:
            a = np.zeros(n, dtype=np.int8)
            for k in keys:
                if k not in self.button_to_idx:
                    raise ValueError(f"unsupported buttons in this env.buttons: {self.buttons}")
                a[self.button_to_idx[k]] = 1
            self._mapped.append(a)

    def action(self, act):
        return self._mapped[int(act)].copy()
    

class LifeTerminationWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self._prev_lives = None

    def _get_lives(self, info):
        if not isinstance(info, dict):
            return None
        if "lives" in info:
            return int(info["lives"])
        return None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_lives = self._get_lives(info)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        lives = self._get_lives(info)

        died = False
        if lives is not None and self._prev_lives is not None:
            if lives < self._prev_lives:
                died = True
        self._prev_lives = lives

        if died:
            terminated = True
            if isinstance(info, dict):
                info = dict(info)
                info["death"] = True

        return obs, reward, terminated, truncated, info


class ExtraInfoWrapper(gym.Wrapper):
    """
    Attach extra RAM-derived signals (HUD timer, x-position) to info.
    """

    TIMER_HUNDREDS = 0x0F31
    TIMER_TENS = 0x0F32
    TIMER_ONES = 0x0F33
    # In SMW RAM, $0094 stores the low byte and $0095 stores the high byte.
    X_POS_LOW = 0x0094
    X_POS_HIGH = 0x0095

    def __init__(self, env):
        super().__init__(env)
        self._episode_start_x = None

    def _get_ram(self):
        base_env = self.env.unwrapped
        if not hasattr(base_env, "get_ram"):
            return None
        return base_env.get_ram()

    def _read_time_left(self, ram):
        if ram is None:
            return None
        hundreds = int(ram[self.TIMER_HUNDREDS]) & 0x0F
        tens = int(ram[self.TIMER_TENS]) & 0x0F
        ones = int(ram[self.TIMER_ONES]) & 0x0F
        return hundreds * 100 + tens * 10 + ones

    def _read_x_pos(self, ram):
        if ram is None:
            return None
        low = int(ram[self.X_POS_LOW])
        high = int(ram[self.X_POS_HIGH])
        return (high << 8) | low

    def _inject_extra(self, info):
        ram = self._get_ram()
        time_left = self._read_time_left(ram)
        x_pos = self._read_x_pos(ram)
        if time_left is None and x_pos is None:
            return info
        if not isinstance(info, dict):
            info = {}
        # copy to avoid mutating shared dict instances
        info = dict(info)
        if time_left is not None:
            info["time_left"] = time_left
        if x_pos is not None:
            if self._episode_start_x is None:
                self._episode_start_x = x_pos
            info["x_pos"] = max(0, x_pos - self._episode_start_x)
        return info

    def reset(self, **kwargs):
        self._episode_start_x = None
        obs, info = self.env.reset(**kwargs)
        info = self._inject_extra(info)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = self._inject_extra(info)
        return obs, reward, terminated, truncated, info

# 可能可以改
class AuxObservationWrapper(gym.Wrapper):
    """
    Convert image observations into a dict that also exposes scalar features (step/time).
    """

    def __init__(self, env, step_normalizer: float = 18000.0, time_normalizer: float = 300.0):
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Box):
            raise TypeError("AuxObservationWrapper expects a Box observation space as the image input")
        self.image_space = env.observation_space
        self.step_normalizer = max(step_normalizer, 1.0)
        self.time_normalizer = max(time_normalizer, 1.0)
        scalar_low = np.full((2,), -np.inf, dtype=np.float32)
        scalar_high = np.full((2,), np.inf, dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "image": self.image_space,
                "scalars": gym.spaces.Box(low=scalar_low, high=scalar_high, dtype=np.float32),
            }
        )
        self._step_count = 0

    def _make_obs(self, obs, info):
        time_left = float(info.get("time_left", 0.0)) if isinstance(info, dict) else 0.0
        time_feat = np.clip(time_left / self.time_normalizer, 0.0, 1.0)
        step_feat = np.clip(self._step_count / self.step_normalizer, 0.0, 1.0)
        scalars = np.array([step_feat, time_feat], dtype=np.float32)
        return {"image": obs, "scalars": scalars}

    def reset(self, **kwargs):
        self._step_count = 0
        obs, info = self.env.reset(**kwargs)
        return self._make_obs(obs, info), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        return self._make_obs(obs, info), reward, terminated, truncated, info



# 一定要改
# class RewardOverrideWrapper(gym.Wrapper):
#     """
#     Replace environment reward with custom shaping
#     """

#     def __init__(
#         self,
#         env,
#         win_reward: float = 400.0,
#     ):
#         super().__init__(env)
#         self.win_reward = win_reward
#         self._prev_score = None

#     def _reset_trackers(self, info):
#         self._prev_score = info.get("score", 0)
#         self._max_x = 0
#         self.ep_dist_reward = 0.0
#         self.ep_death_penalty = 0.0

#     def reset(self, **kwargs):
#         obs, info = self.env.reset(**kwargs)
#         if not isinstance(info, dict):
#             info = {}
#         self._reset_trackers(info)
#         return obs, info

#     def step(self, action):
#         obs, _, terminated, truncated, info = self.env.step(action)
#         if not isinstance(info, dict):
#             info = {}

#         reward = 0.0

#         current_x = info.get("x_pos", 0)
#         step_dist_reward = 0.0
#         if current_x > self._max_x:
#             dx = current_x - self._max_x
#             step_dist_reward = 0.01 *dx
#             reward += step_dist_reward 
#             self._max_x = current_x
#             self.ep_dist_reward += step_dist_reward

        
#         if terminated or truncated:
#             if info.get("flag_get", False):
#                 reward += self.win_reward 
#             else:
#                 step_death_penalty = -5.0
#                 reward += step_death_penalty

#             self.ep_death_penalty += step_death_penalty
    
#             info["episode_metrics"] = {
#                 "dist_reward": self.ep_dist_reward,
#                 "death_penalty": self.ep_death_penalty,
#             }
#             self._reset_trackers(info)

#         return obs, reward, terminated, truncated, info

# 第2版
# class RewardOverrideWrapper(gym.Wrapper):
#     def __init__(self, env, win_reward: float = 400.0):
#         super().__init__(env)
#         self.win_reward = win_reward
        
#         # 紀錄上一幀的狀態
#         self._prev_score = None
#         self._prev_coins = None
#         self._max_x = 0  # 紀錄「歷史最遠位置」，對應評分的 max_x_pos

#     def _reset_trackers(self, info):
#         self._prev_score = info.get("score", 0)
#         self._prev_coins = info.get("coins", 0)
#         self._max_x = info.get("x_pos", 0)

#     def reset(self, **kwargs):
#         obs, info = self.env.reset(**kwargs)
#         if not isinstance(info, dict):
#             info = {}
#         self._reset_trackers(info)
#         return obs, info

#     def step(self, action):
#         obs, _, terminated, truncated, info = self.env.step(action)
#         if not isinstance(info, dict):
#             info = {}

#         reward = 0.0

#         # --- 1. Max X Position (權重 0.01) ---
#         # 評分標準是看 "max_x_pos"，所以我們只獎勵「突破歷史最遠紀錄」的行為
#         # 這樣可以避免 AI 在原地左右徘徊刷分
#         current_x = info.get("x_pos", 0)
#         if current_x > self._max_x:
#             dx = current_x - self._max_x
#             reward += 0.01 * dx  # 依據公式設定係數 0.01
#             self._max_x = current_x

#         # --- 2. Score (權重 0.1) ---
#         current_score = info.get("score", 0)
#         if self._prev_score is not None:
#             dscore = current_score - self._prev_score
#             if dscore > 0:
#                 reward += 0.01 * dscore # 依據公式設定係數 0.1
#         self._prev_score = current_score

#         # --- 3. Coins (權重 1.0) ---
#         current_coins = info.get("coins", 0)
#         if self._prev_coins is not None:
#             dcoins = current_coins - self._prev_coins
#             if dcoins > 0:
#                 reward += 1.0 * dcoins # 依據公式設定係數 1.0
#         self._prev_coins = current_coins

#         # --- 4. 輔助懲罰 (Time Penalty) ---
#         # 雖然評分公式沒寫，但為了防止 AI 為了刷分而故意不肯過關，
#         # 我們還是要給一點點微小的時間壓力 (比走路獎勵小很多)
#         reward -= 0.001 

#         # --- 5. 終局處理 ---
#         if terminated or truncated:
#             if info.get("flag_get", False):
#                 # 過關時，給予一個大獎勵 (相當於移動了很長的距離)
#                 reward += self.win_reward 
#             else:
#                 # 死亡懲罰 (避免 AI 覺得死掉比扣時間划算)
#                 reward -= 50.0
#             self._reset_trackers(info)

#         return obs, reward, terminated, truncated, info

# 第3版
# class RewardOverrideWrapper(gym.Wrapper):
#     def __init__(self, env, win_reward: float = 1000.0): # ⚠️ 建議把過關獎勵調大到 1000
#         super().__init__(env)
#         self.win_reward = win_reward
        
#         self._prev_score = None
#         self._prev_coins = None
#         self._max_x = 0

#     def _reset_trackers(self, info):
#         self._prev_score = info.get("score", 0)
#         self._prev_coins = info.get("coins", 0)
#         self._max_x = info.get("x_pos", 0)

#         # --- 1. 新增：初始化單局累計帳本 ---
#         self.ep_dist_reward = 0.0
#         self.ep_coin_reward = 0.0
#         self.ep_score_reward = 0.0
#         self.ep_time_penalty = 0.0
#         self.ep_death_penalty = 0.0

#     def reset(self, **kwargs):
#         obs, info = self.env.reset(**kwargs)
#         if not isinstance(info, dict):
#             info = {}
#         self._reset_trackers(info)
#         return obs, info

#     def step(self, action):
#         obs, _, terminated, truncated, info = self.env.step(action)
#         if not isinstance(info, dict):
#             info = {}

#         reward = 0.0
#         current_x = info.get("x_pos", 0)

#         # --- 分段式距離獎勵 ---
#         step_dist_reward = 0.0 # 先歸零，避免上一幀殘留

#         # --- 1. 分段式距離獎勵 (Tiered Distance Reward) ---
#         if current_x > self._max_x:
#             start_x = self._max_x
#             end_x = current_x
            
#             # 定義區段門檻
#             T1 = 1000
#             T2 = 2000
            
#             dist_reward = 0.0
            
#             # 區段 1: 0 ~ 1000 (權重 1.0)
#             # 計算 start_x 到 end_x 之間有多少落在 0~1000 裡
#             seg1 = max(0, min(end_x, T1) - max(start_x, 0))
#             dist_reward += seg1 * 0.02
            
#             # 區段 2: 1000 ~ 2000 (權重 0.1)
#             seg2 = max(0, min(end_x, T2) - max(start_x, T1))
#             dist_reward += seg2 * 0.01
            
#             # 區段 3: 2000 ~ 無限 (權重 0.01)
#             seg3 = max(0, end_x - max(start_x, T2))
#             dist_reward += seg3 * 0.001
            
#             # 加上防呆 (避免模擬器讀值跳動太大)
#             if (end_x - start_x) < 100:
#                 reward += dist_reward
#                 # 2. 新增：累加距離獎勵
#                 self.ep_dist_reward += step_dist_reward
                
#             self._max_x = current_x

#         # --- 2. 其他獎勵 (建議配合距離獎勵的倍率做調整) ---
        
#         # 分數 (原本 0.01，因為距離分變大了，這裡維持或稍微調低以免 AI 只想打怪)
#         current_score = info.get("score", 0)
#         if self._prev_score is not None:
#             dscore = current_score - self._prev_score
#             if dscore > 0:
#                 step_score_reward = 0.01 * dscore
#                 reward += step_score_reward
#                 # 2. 新增：累加分數獎勵
#                 self.ep_score_reward += step_score_reward
#         self._prev_score = current_score

#         # 金幣 (原本 1.0，現在距離 1步就 1分，金幣可能要調大一點才有吸引力，例如 5.0)
#         current_coins = info.get("coins", 0)
#         if self._prev_coins is not None:
#             dcoins = current_coins - self._prev_coins
#             if dcoins > 0:
#                 step_coin_reward = 0.05 * dcoins
#                 reward += step_coin_reward
#                 # 2. 新增：累加分數獎勵
#                 self.ep_coin_reward += step_coin_reward
#         self._prev_coins = current_coins

#         # 時間懲罰 (稍微加重一點點，因為總分變大了)
#         step_time_penalty = -0.005
#         reward += step_time_penalty
#         # 2. 新增：累加時間懲罰
#         self.ep_time_penalty += step_time_penalty

#         # --- 3. 終局處理 ---
#         if terminated or truncated:
#             step_death_penalty = 0.0 # 暫存變數
#             if info.get("flag_get", False):
#                 # 過關獎勵必須夠大，不然 AI 跑完前 500 公尺拿到 500 分就不想努力了
#                 reward += self.win_reward 
#                 print(f"FLAG GET! Final Reward Added: {self.win_reward}")
#             else:
#                 # 重要：死亡懲罰必須加重！
#                 # 因為前 1000 步隨便跑都有幾百程，如果死掉只扣 10 分，AI 會變成自殺突擊隊
#                 step_death_penalty = -10.0
#                 reward += step_death_penalty

#             # 2. 新增：累加死亡懲罰
#             self.ep_death_penalty += step_death_penalty
            
#             # 3. 重點：把帳本塞進 info 給 Callback 讀取
#             info["episode_metrics"] = {
#                 "dist_reward": self.ep_dist_reward,
#                 "coin_reward": self.ep_coin_reward,
#                 "score_reward": self.ep_score_reward,
#                 "time_penalty": self.ep_time_penalty,
#                 "death_penalty": self.ep_death_penalty,
#                 # 順便算一個總分檢查用
#                 "total_extra": self.ep_dist_reward + self.ep_coin_reward + self.ep_time_penalty + self.ep_death_penalty
#             }

#             self._reset_trackers(info)

#         return obs, reward, terminated, truncated, info

# 第4版
class RewardOverrideWrapper(gym.Wrapper):
    def __init__(self, env, win_reward: float = 100):
        super().__init__(env)
        self.win_reward = win_reward
        self._current_x = 0
        self._current_lives = 0
        self._current_score = 0
        self._current_coins = 0
        self.GOAL_X = 5000
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # 初始化座標與生命
        self._current_x = info.get('x_pos', 0)
        self._current_lives = info.get('lives', 0)
        self._current_score = info.get('score', 0)
        self._current_coins = info.get('coins', 0)
        return obs, info

    def step(self, action):
        # 1. 執行動作
        obs, _original_reward, terminated, truncated, info = self.env.step(action)
        
        # 2. 抓取新的資訊
        x_pos = info.get('x_pos', 0)
        lives = info.get('lives', 0)
        score = info.get('score', 0)
        coins = info.get('coins', 0)
        
        # -----------------------------------------------------
        # 🔥 核心邏輯：仿造 gym-super-mario-bros 的內建公式
        # Reward = (現在座標 - 上次座標) + 死亡懲罰
        # -----------------------------------------------------
        custom_reward = 0.0
        # A. 計算移動獎勵 (v)
        # 往右走是正分，往左走是負分，不動是 0 分
        # custom_reward = (x_pos - self._current_x)
        custom_reward += (x_pos - self._current_x) * 0.05
        
        # B. 計算死亡懲罰 (d)
        # 如果生命值變少，代表死掉了，扣重分 (Nick 用的環境是扣 15)
        if lives < self._current_lives:
            custom_reward -= 10
            
        # C. 金幣獎勵 (權重: 2.5 ~ 5.0)
        # 邏輯：吃到金幣通常有點難度，應該給予相當於「多走幾步路」的獎勵
        # 這裡設定 2.5，代表吃 1 個金幣 = 往前走 2.5 格的價值
        d_coins = coins - self._current_coins
        if d_coins > 0:
            custom_reward += d_coins

        # D. 分數獎勵 (權重: 0.02)
        # 邏輯：踩死一隻栗寶寶通常是 100 分。
        # 如果權重設 0.02，那踩死一隻怪 = 100 * 0.02 = 2.0 分 (相當於走 2 格)
        # 這樣 AI 會覺得「順路踩死怪物」是划算的，但不會為了踩怪而往回走太遠
        d_score = score - self._current_score
        if d_score > 0:
            custom_reward += d_score * 0.1
        
        # 時間懲罰
        custom_reward -= 0.01

        if x_pos >= self.GOAL_X:
            terminated = True
        # -----------------------------------------------------
        if terminated or truncated:
            if lives >= self._current_lives:
                custom_reward += self.win_reward
        # 更新狀態供下一步使用
        self._current_x = x_pos
        self._current_lives = lives
        self._current_score = score
        self._current_coins = coins
        
        # 如果過關了 (可以根據 info 判斷，或簡單地給個大獎勵)
        # 這裡保持簡單，不額外加分，因為一直往右跑的分數已經很夠了
        
        return obs, float(custom_reward), terminated, truncated, info
# class RewardOverrideWrapper(gym.Wrapper):
#     def __init__(self, env, win_reward: float = 100): # 1. 改大過關獎勵
#         super().__init__(env)
#         self.win_reward = win_reward
#         self._current_x = 0
#         self._current_lives = 0
#         self._current_score = 0
#         self._current_coins = 0
        
#         # 2. 新增：設定終點線座標 (Yoshi Island 1 大約在 4800)
#         self.GOAL_X = 5000 
        
#     def reset(self, **kwargs):
#         obs, info = self.env.reset(**kwargs)
#         self._current_x = info.get('x_pos', 0)
#         self._current_lives = info.get('lives', 0)
#         self._current_score = info.get('score', 0)
#         self._current_coins = info.get('coins', 0)
#         return obs, info

#     def step(self, action):
#         obs, _original_reward, terminated, truncated, info = self.env.step(action)
        
#         # 抓取資訊
#         x_pos = info.get('x_pos', 0)
#         lives = info.get('lives', 0)
#         score = info.get('score', 0)
#         coins = info.get('coins', 0)
        
#         custom_reward = 0.0
        
#         # -----------------------------------------------------
#         # 3. 修改移動獎勵邏輯 (防止重生倒扣 & 移除過小的權重)
#         # -----------------------------------------------------
        
#         # 判斷是否死亡
#         is_dead = lives < self._current_lives
        
#         # 計算位移
#         diff_x = x_pos - self._current_x
        
#         # A. 移動獎勵
#         if is_dead:
#             # 如果死掉，忽略位移 (防止 x 從 3000 變回 200 導致扣分 -2800)
#             pass
#         elif diff_x < -10:
#             # 防止其他異常傳送導致的倒扣
#             pass
#         else:
#             # 建議移除 * 0.05，直接 1:1，這樣數學比較直觀
#             # 如果你要用 0.05，那你的 Win Reward 也要依比例縮小
#             custom_reward += diff_x * 0.05
        
#         # B. 死亡懲罰 (建議加大一點)
#         if is_dead:
#             custom_reward -= 10 # 讓它痛一點，它才不敢死
            
#         # C. 金幣獎勵
#         d_coins = coins - self._current_coins
#         if d_coins > 0:
#             custom_reward += d_coins  # 給大一點，吃金幣相當於走 50 步
            
#         # D. 分數獎勵
#         d_score = score - self._current_score
#         if d_score > 0:
#             custom_reward += d_score * 0.1 # 殺一隻怪(100分) = 10 獎勵
            
#         # E. 時間懲罰
#         custom_reward -= 0.01

#         # -----------------------------------------------------
#         # 4. 修改過關判定 (強制截斷)
#         # -----------------------------------------------------
#         # 不要只依賴 terminated，改用座標判斷
#         if x_pos >= self.GOAL_X:
#             terminated = True # 強制結束遊戲
#             custom_reward += self.win_reward
#             # print(f"🎉 抵達終點！獎勵: {self.win_reward}") # Debug用

#         # -----------------------------------------------------
        
#         # 更新狀態
#         self._current_x = x_pos
#         self._current_lives = lives
#         self._current_score = score
#         self._current_coins = coins
        
#         return obs, float(custom_reward), terminated, truncated, info

class InfoLogger(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if reward > 0 or terminated:
            print(info)
        return obs, reward, terminated, truncated, info

COMBOS = [
    # [],                  # 0: NOOP
    # ["RIGHT"],           # 1: 走右
    # ["LEFT"],            # 2: 走左（可選）
    # # ["DOWN"],            # 3: 下蹲
    # ["A"],               # 4: 跳
    # # ["B"],               # 5: 跑
    # ["RIGHT", "A"],      # 6: 右 + 跳
    # ["RIGHT", "B"],      # 7: 右 + 跑
    # ["RIGHT", "A", "B"], # 8: 右 + 跳 + 跑
    # # ["LEFT", "A"],       # 10: 左 + 跳
    # # ["LEFT", "B"],       # 11: 左 + 跑
    # # ["LEFT", "A", "B"],  # 12: 左 + 跳 + 跑
    [],                      # 0. 不動
    ['RIGHT'],               # 1. 向右走
    ['RIGHT', 'B'],          # 2. 向右 + 跳 (B是普通跳)
    ['RIGHT', 'Y'],          # 3. 向右 + 跑 (Y是加速)
    ['RIGHT', 'B', 'Y'],     # 4. 向右 + 跳 + 跑 (過大坑必備)
    ['A'],                   # 5. 旋轉跳 (A是旋轉跳，有些特定怪要用這招踩)
    ['LEFT'],                # 6. 向左
]
import retro
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv
def make_base_env(game: str, state: str):
    env = retro.make(game=game, state=state, render_mode="rgb_array")
    # skip=4 代表：AI 做一次決定，遊戲跑 4 幀
    env = MaxAndSkipEnv(env, skip=4)
    env = PreprocessObsWrapper(env)
    env = DiscreteActionWrapper(env, COMBOS)
    env = ExtraInfoWrapper(env)
    env = LifeTerminationWrapper(env)
    env = RewardOverrideWrapper(env)
    env = AuxObservationWrapper(env)
    return env
