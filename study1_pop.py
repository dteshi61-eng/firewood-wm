"""
study1.py — 薪とりシミュレーション Study 1

5×5のグリッドに薪が8本（生えない）。2体のエージェントが薪を集める。
- 同じ相方・同じ薪の配置で5試行（1ブロック）。世界モデルの記憶はブロックの間引き継ぐ。
- 報酬は共同：どちらかが薪を1本取ると、2体とも +1。
- 移動コストは本人払い：上下左右に動くたびに、動いた本人だけ -0.02。その場にとどまるのは無料。
- 全体が見える。世界モデルは「相方の次の行動」も予測する（他者予測あり）。

条件
  --partner wm      2体とも世界モデルで、一緒に学習する
  --partner random  エージェント0は世界モデル、相方はランダムウォーク

学習:  python study1.py --partner wm --seed 0 --outdir runs/wm_s0
評価:  python study1.py --mode eval --focal runs/wm_s0:0 --partner_spec random --out eval.json
動画:  python study1.py --mode render --focal runs/wm_s0:0 --partner_spec runs/wm_s0:1 --out wm.gif
       （runs/wm_s0:0@100 のように書くと、100ブロック時点のスナップショットを使う）
       （--partner_spec は random か、 runs/wm_s1:1 のように「実験フォルダ:エージェント番号」）
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.distributions as td
import torch.nn as nn
import torch.nn.functional as F

N_ACT = 5                    # 0:その場 1:上 2:下 3:左 4:右
MOVES = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


# =====================================================================
# 環境
# =====================================================================
class Firewood:
    def __init__(self, size=5, n_wood=8, trial_len=30, n_trials=5, move_cost=0.02, seed=0):
        self.size, self.n_wood, self.trial_len, self.n_trials = size, n_wood, trial_len, n_trials
        self.move_cost = move_cost
        self.rng = np.random.default_rng(seed)

    @property
    def obs_dim(self):
        # 薪の地図 + 自分の位置 + 相方の位置 + 試行内の残り時間 + 何試行目か（one-hot）
        return self.size * self.size + 4 + 1 + self.n_trials

    def new_block(self):
        """新しいブロック：薪の配置を決める（5試行とも同じ）。出現場所は対角の角に固定。"""
        s = self.size - 1
        self.start = [(0, 0), (s, s)]                      # エージェント0は左上、エージェント1は右下
        corners = {0, self.size ** 2 - 1}
        free = [c for c in range(self.size ** 2) if c not in corners]
        cells = self.rng.choice(free, self.n_wood, replace=False)
        self.wood0 = np.zeros((self.size, self.size), np.float32)
        for c in cells:
            self.wood0[divmod(int(c), self.size)] = 1.0
        self.trial = -1

    def reset_trial(self):
        self.trial += 1
        self.t = 0
        self.pos = list(self.start)
        self.wood = self.wood0.copy()
        self.hist = [[p] for p in self.pos]          # 無駄足の判定用の位置の履歴
        self.m = {"clear_time": self.trial_len, "collected": [0, 0], "moves": [0, 0],
                  "moves_pre": [0, 0], "moves_post": [0, 0],   # 取り終わる前／後の移動回数
                  "waste": [0, 0], "where": [[], []]}
        return [self._obs(i) for i in range(2)]

    def _obs(self, i):
        s = self.size - 1
        trial = np.zeros(self.n_trials, np.float32)
        trial[self.trial] = 1.0
        return np.concatenate([
            self.wood.ravel(),
            np.array(self.pos[i], np.float32) / s,
            np.array(self.pos[1 - i], np.float32) / s,
            np.array([1.0 - self.t / self.trial_len], np.float32),
            trial,
        ]).astype(np.float32)

    @staticmethod
    def _dist(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def step(self, actions):
        s = self.size - 1
        moved = [0.0, 0.0]
        got = [0, 0]
        wood_left = self.wood.sum() > 0                   # この歩の始めに薪が残っていたか
        for i in self.rng.permutation(2):                 # 動く順番はランダム
            a = int(actions[i])
            if a == 0:
                continue
            moved[i] = 1.0                                # 動こうとしたらコスト（壁や相方にぶつかっても）
            dr, dc = MOVES[a]
            r, c = self.pos[i]
            nxt = (min(max(r + dr, 0), s), min(max(c + dc, 0), s))
            if nxt != self.pos[1 - i]:
                self.pos[i] = nxt
            r, c = self.pos[i]
            if self.wood[r, c] > 0:                       # 薪のマスに入ったら自動で取る
                self.wood[r, c] = 0.0
                got[i] += 1
                self.m["where"][i].append((r, c))
                j = 1 - i                                 # 無駄足：相方が直前3歩でこの薪に近づき続けていたか
                h = self.hist[j][-3:] + [self.pos[j]]
                if len(h) == 4:
                    d = [self._dist(p, (r, c)) for p in h]
                    if d[0] > d[1] > d[2] >= d[3] and d[3] <= 2:
                        self.m["waste"][j] += 1
        for i in range(2):
            self.hist[i].append(self.pos[i])
            self.m["moves"][i] += int(moved[i])
            self.m["moves_pre" if wood_left else "moves_post"][i] += int(moved[i])
            self.m["collected"][i] += got[i]
        joint = float(sum(got))
        rewards = [joint - self.move_cost * moved[i] for i in range(2)]
        self.t += 1
        if self.wood.sum() == 0 and self.m["clear_time"] == self.trial_len:
            self.m["clear_time"] = self.t
        done = self.t >= self.trial_len                   # 取り尽くしても30歩までは続く（ブロックの長さを揃える）
        return [self._obs(i) for i in range(2)], rewards, done

    def trial_metrics(self):
        m = self.m
        w0, w1 = m["where"]
        terr = float(np.linalg.norm(np.mean(w0, 0) - np.mean(w1, 0))) if w0 and w1 else float("nan")
        total = sum(m["collected"])
        # 盤面を対角線で二分する：左上（エージェント0の出発点）側と、右下（相方の出発点）側。対角線上は中立。
        s = self.size - 1
        own = lambda r, c: r + c < s
        partner = lambda r, c: r + c > s
        left = [(int(r), int(c)) for r, c in np.argwhere(self.wood > 0)]
        return {"clear_time": m["clear_time"], "collected": total,
                "left_total": len(left),
                "left_own_side": int(sum(own(r, c) for r, c in left)),
                "left_partner_side": int(sum(partner(r, c) for r, c in left)),
                "focal_on_partner_side": int(sum(partner(int(r), int(c)) for r, c in w0)),
                "moves_pre0": m["moves_pre"][0], "moves_pre1": m["moves_pre"][1],
                "moves_post0": m["moves_post"][0], "moves_post1": m["moves_post"][1],
                "steps_after_clear": self.trial_len - m["clear_time"],
                "share0": m["collected"][0] / total if total else float("nan"),
                "moves0": m["moves"][0], "moves1": m["moves"][1],
                "waste0": m["waste"][0], "waste1": m["waste"][1], "territory": terr}


# =====================================================================
# 世界モデル（小さなRSSM、他者予測つき）
# =====================================================================
def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o))


class RSSM(nn.Module):
    def __init__(self, obs_dim, embed=128, deter=128, stoch=16, hidden=128, other_in=False):
        super().__init__()
        self.deter, self.stoch, self.other_in = deter, stoch, other_in
        self.enc = mlp(obs_dim, hidden, embed)
        # other_in=True（計画に他者予測を使う条件）では、相方の行動も「世界の動き方」の入力にする
        self.img_in = nn.Linear(stoch + N_ACT * (2 if other_in else 1), hidden)
        self.gru = nn.GRUCell(hidden, deter)
        self.prior_net = mlp(deter, hidden, 2 * stoch)
        self.post_net = mlp(deter + embed, hidden, 2 * stoch)
        feat = deter + stoch
        self.dec = mlp(feat, hidden, obs_dim)      # 観測の予測
        self.rew = mlp(feat, hidden, 1)            # 報酬の予測
        self.other = mlp(feat, hidden, N_ACT)      # 相方の次の行動の予測（他者予測）

    def initial(self, b, device):
        return torch.zeros(b, self.deter, device=device), torch.zeros(b, self.stoch, device=device)

    @staticmethod
    def dist(params):
        mean, std = params.chunk(2, -1)
        return td.Independent(td.Normal(mean, F.softplus(std) + 0.1), 1)

    def img_step(self, h, z, a, a_other=None):
        x = [z, a] + ([a_other if a_other is not None else torch.zeros_like(a)] if self.other_in else [])
        h = self.gru(F.elu(self.img_in(torch.cat(x, -1))), h)
        return h, self.prior_net(h)

    def obs_step(self, h, z, a, embed, a_other=None):
        h, prior = self.img_step(h, z, a, a_other)
        return h, prior, self.post_net(torch.cat([h, embed], -1))


class WMAgent:
    kind = "wm"

    def __init__(self, obs_dim, cfg, device, plan_other=None):
        self.cfg, self.device = cfg, device
        # plan_other=True：相方の行動を予測ヘッドで予測し、その予測を想像（計画）の中で使う
        self.plan_other = bool(getattr(cfg, "plan_other", False) if plan_other is None else plan_other)
        self.wm = RSSM(obs_dim, other_in=self.plan_other).to(device)
        feat = self.wm.deter + self.wm.stoch
        self.actor = mlp(feat, 128, N_ACT).to(device)
        self.critic = mlp(feat, 128, 1).to(device)
        self.slow_critic = mlp(feat, 128, 1).to(device)
        self.slow_critic.load_state_dict(self.critic.state_dict())
        self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=3e-4)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=1e-4)
        self.ret_scale = 1.0
        self.reset_state()

    def reset_state(self):
        """ブロックの始めだけ記憶をリセットする（試行の間は引き継ぐ）。"""
        self.h, self.z = self.wm.initial(1, self.device)
        self.prev_a, self.first = 0, True

    @torch.no_grad()
    def act(self, obs, explore=True, other_prev=None):
        o = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        a = F.one_hot(torch.tensor([self.prev_a], device=self.device), N_ACT).float()
        ao = None
        if self.plan_other:                                    # 直前の相方の行動（位置の変化から分かる情報）
            ao = F.one_hot(torch.tensor([other_prev or 0], device=self.device), N_ACT).float()
            if self.first or other_prev is None:
                ao = ao * 0
        if self.first:
            a = a * 0
        self.h, _, post = self.wm.obs_step(self.h, self.z, a, self.wm.enc(o), ao)
        self.z = RSSM.dist(post).sample()
        logits = self.actor(torch.cat([self.h, self.z], -1))
        act = int(td.Categorical(logits=logits).sample()) if explore else int(logits.argmax(-1))
        self.prev_a, self.first = act, False
        return act

    def train_step(self, batch, rng):
        cfg, wm = self.cfg, self.wm
        obs, prev_act, prev_rew, other = (torch.as_tensor(x, device=self.device) for x in batch)
        B, L = obs.shape[:2]
        embed = wm.enc(obs)
        h, z = wm.initial(B, self.device)
        hs, zs, priors, posts = [], [], [], []
        for t in range(L):                                       # 1ブロック（150歩）を通して記憶を学習する
            a = F.one_hot(prev_act[:, t].long(), N_ACT).float() * (1.0 if t > 0 else 0.0)
            ao = None
            if wm.other_in:                                      # 直前の相方の実際の行動を入力に
                ao = F.one_hot(other[:, max(t - 1, 0)].long(), N_ACT).float() * (1.0 if t > 0 else 0.0)
            h, prior, post = wm.obs_step(h, z, a, embed[:, t], ao)
            z = RSSM.dist(post).rsample()
            hs.append(h); zs.append(z); priors.append(prior); posts.append(post)
        h, z = torch.stack(hs, 1), torch.stack(zs, 1)
        prior, post = torch.stack(priors, 1), torch.stack(posts, 1)
        feat = torch.cat([h, z], -1)

        recon = F.mse_loss(wm.dec(feat), obs, reduction="none").sum(-1).mean()
        rew_loss = F.mse_loss(wm.rew(feat[:, 1:]).squeeze(-1), prev_rew[:, 1:])
        other_loss = F.cross_entropy(wm.other(feat).reshape(-1, N_ACT), other.long().reshape(-1))
        d = RSSM.dist
        kl_dyn = td.kl_divergence(d(post.detach()), d(prior)).mean()
        kl_rep = td.kl_divergence(d(post), d(prior.detach())).mean()
        kl = 0.8 * kl_dyn.clamp(min=cfg.free_bits) + 0.2 * kl_rep.clamp(min=cfg.free_bits)
        loss = recon + rew_loss + kl + cfg.other_coef * other_loss
        self.opt_wm.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 100.0); self.opt_wm.step()

        with torch.no_grad():                                    # 想像の中で方策を学ぶ
            idx = torch.as_tensor(rng.choice(B * L, min(cfg.imag_starts, B * L), replace=False), device=self.device)
            h = h.reshape(-1, wm.deter)[idx].detach()
            z = z.reshape(-1, wm.stoch)[idx].detach()
            feats, acts = [torch.cat([h, z], -1)], []
            for _ in range(cfg.horizon_imag):
                a = td.Categorical(logits=self.actor(feats[-1])).sample()
                ao = None
                if wm.other_in:                                  # 相方の行動を予測ヘッドで予測し、その予測のもとで先を想像する
                    ao = F.one_hot(td.Categorical(logits=wm.other(feats[-1])).sample(), N_ACT).float()
                h, prior = wm.img_step(h, z, F.one_hot(a, N_ACT).float(), ao)
                z = RSSM.dist(prior).sample()
                feats.append(torch.cat([h, z], -1)); acts.append(a)
            feats, acts = torch.stack(feats), torch.stack(acts)
            rewards = wm.rew(feats[1:]).squeeze(-1)
            values = self.slow_critic(feats).squeeze(-1)
            rets, R = [], values[-1]
            for k in reversed(range(cfg.horizon_imag)):
                R = rewards[k] + cfg.gamma * ((1 - cfg.lam) * values[k + 1] + cfg.lam * R)
                rets.append(R)
            rets = torch.stack(rets[::-1])
            spread = (torch.quantile(rets, 0.95) - torch.quantile(rets, 0.05)).item()
            self.ret_scale = 0.99 * self.ret_scale + 0.01 * max(1.0, spread)

        v = self.critic(feats[:-1]).squeeze(-1)
        critic_loss = F.mse_loss(v, rets)
        self.opt_critic.zero_grad(); critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0); self.opt_critic.step()

        dist = td.Categorical(logits=self.actor(feats[:-1]))
        adv = (rets - v.detach()) / self.ret_scale
        actor_loss = -(dist.log_prob(acts) * adv).mean() - cfg.ent_coef * dist.entropy().mean()
        self.opt_actor.zero_grad(); actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0); self.opt_actor.step()

        with torch.no_grad():
            for p, sp in zip(self.critic.parameters(), self.slow_critic.parameters()):
                sp.mul_(0.98).add_(0.02 * p)
        return {"recon": recon.item(), "rew": rew_loss.item(), "kl": kl_dyn.item(),
                "other": other_loss.item(), "critic": critic_loss.item(), "actor": actor_loss.item()}

    def state_dict(self):
        sd = {k: getattr(self, k).state_dict() for k in
              ("wm", "actor", "critic", "slow_critic", "opt_wm", "opt_actor", "opt_critic")}
        sd["ret_scale"] = self.ret_scale
        return sd

    def load_state_dict(self, sd):
        for k, v in sd.items():
            if k == "ret_scale":
                self.ret_scale = v
            else:
                getattr(self, k).load_state_dict(v)


class RandomAgent:
    kind = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset_state(self):
        pass

    def act(self, obs, explore=True, other_prev=None):
        return int(self.rng.integers(0, N_ACT))


# =====================================================================
# リプレイ（1ブロック = 150歩を1単位で保存）
# =====================================================================
class BlockReplay:
    def __init__(self, capacity, L, obs_dim):
        self.cap, self.n = capacity, 0
        self.obs = np.zeros((capacity, L, obs_dim), np.float32)
        self.prev_act = np.zeros((capacity, L), np.int64)
        self.prev_rew = np.zeros((capacity, L), np.float32)
        self.other = np.zeros((capacity, L), np.int64)

    def add(self, obs, prev_act, prev_rew, other):
        i = self.n % self.cap
        self.obs[i], self.prev_act[i], self.prev_rew[i], self.other[i] = obs, prev_act, prev_rew, other
        self.n += 1

    def sample(self, B, rng):
        idx = rng.integers(0, min(self.n, self.cap), B)
        return self.obs[idx], self.prev_act[idx], self.prev_rew[idx], self.other[idx]

    def save(self, path):
        k = min(self.n, self.cap)
        np.savez_compressed(path, n=self.n, obs=self.obs[:k], prev_act=self.prev_act[:k],
                            prev_rew=self.prev_rew[:k], other=self.other[:k])

    def load(self, path):
        d = np.load(path)
        k = len(d["obs"])
        self.n = int(d["n"])
        self.obs[:k], self.prev_act[:k], self.prev_rew[:k], self.other[:k] = d["obs"], d["prev_act"], d["prev_rew"], d["other"]


# =====================================================================
# 1ブロックを回す（学習でも評価でも使う）
# =====================================================================
def run_block(env, agents, explore=True, random_actions=False, rng=None, frames=None):
    env.new_block()
    for ag in agents:
        ag.reset_state()
    L = env.n_trials * env.trial_len
    rec = {"obs": np.zeros((2, L, env.obs_dim), np.float32), "prev_act": np.zeros((2, L), np.int64),
           "prev_rew": np.zeros((2, L), np.float32), "other": np.zeros((2, L), np.int64)}
    prev_a, prev_r, k, metrics = [0, 0], [0.0, 0.0], 0, []
    for _ in range(env.n_trials):
        obs = env.reset_trial()
        if frames is not None:
            frames.append(snapshot(env))
        done = False
        while not done:
            acts = [ag.act(obs[i], explore, prev_a[1 - i]) for i, ag in enumerate(agents)]
            if random_actions:                                   # 学習の最初はランダムに動いてデータを貯める
                acts = [int(rng.integers(0, N_ACT)) for _ in range(2)]
                for ag in agents:
                    if ag.kind == "wm":
                        ag.prev_a = acts[agents.index(ag)]
            for i in range(2):
                rec["obs"][i, k], rec["prev_act"][i, k], rec["prev_rew"][i, k] = obs[i], prev_a[i], prev_r[i]
                rec["other"][i, k] = acts[1 - i]
            obs, rews, done = env.step(acts)
            if frames is not None:
                frames.append(snapshot(env))
            prev_a, prev_r, k = acts, rews, k + 1
        metrics.append(env.trial_metrics())
    return rec, metrics



def snapshot(env):
    return {"pos": [tuple(p) for p in env.pos], "wood": env.wood.copy(), "t": env.t, "trial": env.trial + 1,
            "got": list(env.m["collected"])}


def render_gif(frames, path, labels=("A", "B"), fps=6, title=""):
    """記録した1ブロックをGIFにする（日本語フォントがなくても読めるよう、図中の文字は英語）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    size = frames[0]["wood"].shape[0]
    fig, ax = plt.subplots(figsize=(4.2, 4.6))
    colors = ["#1f77b4", "#ff7f0e"]

    def draw(k):
        ax.clear()
        f = frames[k]
        ax.set_xlim(-0.5, size - 0.5); ax.set_ylim(size - 0.5, -0.5)
        ax.set_xticks(np.arange(-0.5, size, 1)); ax.set_yticks(np.arange(-0.5, size, 1))   # 線はマスの境目
        ax.grid(True, color="#ddd")
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        wr, wc = np.nonzero(f["wood"])
        ax.scatter(wc, wr, marker="s", s=500, color="#8c564b", alpha=0.85)
        start = max(0, k - 4)                                  # 直近の軌跡
        for i in range(2):
            trail = [frames[j]["pos"][i] for j in range(start, k + 1) if frames[j]["trial"] == f["trial"]]
            if len(trail) > 1:
                ax.plot([p[1] for p in trail], [p[0] for p in trail], color=colors[i], alpha=0.4, lw=3)
            r, c = f["pos"][i]
            ax.scatter([c], [r], s=420, color=colors[i], edgecolor="black", zorder=3)
            ax.text(c, r, labels[i][0], ha="center", va="center", color="white", fontsize=11, weight="bold", zorder=4)
        ax.set_title(f"{title}\nTrial {f['trial']}  Step {f['t']:>2}   wood  {labels[0]}:{f['got'][0]}  {labels[1]}:{f['got'][1]}",
                     fontsize=9)

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def render(cfg):
    """学習済みのエージェントを相方と組ませて1ブロック回し、GIFに書き出す。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    env = Firewood(seed=cfg.seed + 55555, move_cost=cfg.move_cost)
    focal = load_wm(cfg.focal, cfg, device, env.obs_dim)
    partner = RandomAgent(cfg.seed + 7) if cfg.partner_spec == "random" else load_wm(cfg.partner_spec, cfg, device, env.obs_dim)
    frames = []
    run_block(env, [focal, partner], explore=True, frames=frames)
    labels = ("Focal", "Random" if cfg.partner_spec == "random" else "Partner")
    os.makedirs(os.path.dirname(os.path.abspath(cfg.out)), exist_ok=True)
    render_gif(frames, cfg.out, labels=labels, fps=cfg.fps, title=cfg.title)
    print("書き出しました:", cfg.out)

# =====================================================================
# 学習
# =====================================================================
METRIC_COLS = ["clear_time", "collected", "share0", "moves0", "moves1", "waste0", "waste1", "territory"]
# 評価だけで集計する指標（学習中の記録 trials.csv の列は変えない）
EVAL_COLS = METRIC_COLS + ["left_total", "left_own_side", "left_partner_side", "focal_on_partner_side",
                           "moves_pre0", "moves_pre1", "moves_post0", "moves_post1", "steps_after_clear"]


def train(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    env = Firewood(seed=cfg.seed, move_cost=cfg.move_cost)
    L = env.n_trials * env.trial_len
    K = cfg.pop
    if K > 0:
        # 多相手育ち：左上の役（番号0〜K-1）と右下の役（番号K〜2K-1）にK体ずつ。ブロックごとに1体ずつ選んで組ませる
        if cfg.partner != "wm":
            raise SystemExit("--pop は --partner wm と一緒に使ってください")
        pool = [WMAgent(env.obs_dim, cfg, device) for _ in range(2 * K)]
    else:
        pool = [WMAgent(env.obs_dim, cfg, device),
                WMAgent(env.obs_dim, cfg, device) if cfg.partner == "wm" else RandomAgent(cfg.seed + 1)]
    learners = [i for i, ag in enumerate(pool) if ag.kind == "wm"]
    prefill = cfg.prefill_blocks * max(K, 1)           # 多相手育ちでは、1体あたりの準備データが同じになるようにK倍
    total = cfg.blocks + prefill
    cap = total // max(K, 1) + 50                      # 1体が経験するブロック数のおよその上限
    replays = {i: BlockReplay(cap if K > 0 else total, L, env.obs_dim) for i in learners}
    block = 0

    os.makedirs(cfg.outdir, exist_ok=True)
    ckpt = os.path.join(cfg.outdir, "ckpt.pt")
    if not cfg.bench and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        for i in learners:
            pool[i].load_state_dict(ck["agents"][i])
            replays[i].load(os.path.join(cfg.outdir, f"replay{i}.npz"))
        block = ck["block"]
        rng = np.random.default_rng(cfg.seed + 1000 + block)
        env.rng = np.random.default_rng(cfg.seed + 2000 + block)
        print(f"チェックポイントから再開: block={block}")
    with open(os.path.join(cfg.outdir, "config.json"), "w") as f:
        json.dump(vars(cfg), f, ensure_ascii=False, indent=2)
    log_path = os.path.join(cfg.outdir, "trials.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["block", "trial"] + METRIC_COLS)
    pair_path = os.path.join(cfg.outdir, "pairs.csv")
    if K > 0 and not os.path.exists(pair_path):
        with open(pair_path, "w", newline="") as f:
            csv.writer(f).writerow(["block", "left", "right"])

    t0, tb, last_ckpt = time.time(), None, block
    while block < total:
        idx = [int(rng.integers(0, K)), K + int(rng.integers(0, K))] if K > 0 else [0, 1]
        agents = [pool[i] for i in idx]
        rec, metrics = run_block(env, agents, explore=True,
                                 random_actions=block < prefill, rng=rng)
        for r, i in enumerate(idx):
            if i in replays:
                replays[i].add(rec["obs"][r], rec["prev_act"][r], rec["prev_rew"][r], rec["other"][r])
        with open(log_path, "a", newline="") as f:
            w = csv.writer(f)
            for tr, m in enumerate(metrics):
                w.writerow([block, tr + 1] + [round(m[c], 4) if isinstance(m[c], float) else m[c] for c in METRIC_COLS])
        if K > 0:
            with open(pair_path, "a", newline="") as f:
                csv.writer(f).writerow([block] + idx)
        block += 1

        if block > prefill:
            if tb is None:
                tb, b0 = time.time(), block
            for _ in range(cfg.updates_per_block):
                for i in idx:
                    if i in replays and replays[i].n > 0:
                        pool[i].train_step(replays[i].sample(cfg.batch, rng), rng)

        if block % 50 == 0:
            print(f"block {block}/{total}  経過 {(time.time() - t0) / 60:.1f}分", flush=True)

        if cfg.bench and tb is not None and block - b0 >= cfg.bench_blocks:
            sec_per_block = (time.time() - tb) / (block - b0)
            hours = sec_per_block * cfg.blocks / 3600
            print("\n===== 時間の見積もり =====")
            print(f"デバイス: {device} / 条件: partner={cfg.partner} pop={K}")
            print(f"1ブロック（150歩）あたり: {sec_per_block:.2f} 秒")
            print(f"--blocks {cfg.blocks} の1回の学習: 約 {hours:.2f} 時間")
            return

        if not cfg.bench and (block - prefill) in cfg.snapshots:      # 学習途中のスナップショット
            torch.save({"agents": {i: ag.state_dict() for i, ag in enumerate(pool) if ag.kind == "wm"}},
                       os.path.join(cfg.outdir, f"snap_{block - prefill}.pt"))

        if not cfg.bench and block - last_ckpt >= cfg.ckpt_every:
            save_ckpt(cfg, pool, replays, block)
            last_ckpt = block

    save_ckpt(cfg, pool, replays, block)
    with open(os.path.join(cfg.outdir, "done.txt"), "w") as f:
        f.write("ok\n")
    print("学習が終わりました")


def save_ckpt(cfg, agents, replays, block):
    tmp = os.path.join(cfg.outdir, "ckpt.tmp")
    torch.save({"agents": {i: ag.state_dict() for i, ag in enumerate(agents) if ag.kind == "wm"},
                "block": block, "partner": cfg.partner}, tmp)
    for i, rp in replays.items():
        rp.save(os.path.join(cfg.outdir, f"replay{i}.npz"))
    os.replace(tmp, os.path.join(cfg.outdir, "ckpt.pt"))
    print(f"保存しました: block={block}", flush=True)


# =====================================================================
# 評価：学習済みのエージェントを、好きな相方と組ませて5試行ずつ回す
# =====================================================================
def load_wm(spec, cfg, device, obs_dim):
    folder, idx = spec.rsplit(":", 1)
    fname = "ckpt.pt"
    if "@" in idx:                                     # 例: runs/wm_s0:0@200 → 200ブロック時点のスナップショット
        idx, snap = idx.split("@")
        fname = f"snap_{snap}.pt"
    ck = torch.load(os.path.join(folder, fname), map_location=device, weights_only=False)
    plan = False
    cfg_path = os.path.join(folder, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            plan = bool(json.load(f).get("plan_other", False))
    ag = WMAgent(obs_dim, cfg, device, plan_other=plan)
    ag.load_state_dict(ck["agents"][int(idx)])
    return ag


def evaluate(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    env = Firewood(seed=cfg.seed + 99999, move_cost=cfg.move_cost)
    focal = load_wm(cfg.focal, cfg, device, env.obs_dim)
    partner = RandomAgent(cfg.seed + 7) if cfg.partner_spec == "random" else load_wm(cfg.partner_spec, cfg, device, env.obs_dim)
    rows = []
    for b in range(cfg.eval_blocks):
        _, metrics = run_block(env, [focal, partner], explore=True)
        for tr, m in enumerate(metrics):
            rows.append({"block": b, "trial": tr + 1, **m})
    by_trial = {}
    for tr in range(1, env.n_trials + 1):
        sub = [r for r in rows if r["trial"] == tr]
        by_trial[tr] = {c: float(np.nanmean([r[c] for r in sub])) for c in EVAL_COLS}
    out = {"focal": cfg.focal, "partner": cfg.partner_spec, "blocks": cfg.eval_blocks, "by_trial": by_trial, "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(cfg.out)), exist_ok=True)
    tmp = cfg.out + ".tmp"                                   # 書きかけのファイルを残さない
    with open(tmp, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, cfg.out)
    print(f"{cfg.focal} × {cfg.partner_spec}")
    for tr, m in by_trial.items():
        print(f"  試行{tr}: 取り終わり {m['clear_time']:.1f}歩  集めた薪 {m['collected']:.1f}本  "
              f"エージェント0の取り分 {m['share0']:.2f}  取り残し 自分側{m['left_own_side']:.2f}/相方側{m['left_partner_side']:.2f}")


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="train", choices=["train", "eval", "render"])
    p.add_argument("--partner", default="wm", choices=["wm", "random"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="runs/test")
    p.add_argument("--blocks", type=int, default=1000, help="学習するブロック数（1ブロック=5試行=150歩）")
    p.add_argument("--prefill_blocks", type=int, default=20)
    p.add_argument("--updates_per_block", type=int, default=15)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imag_starts", type=int, default=512)
    p.add_argument("--horizon_imag", type=int, default=15)
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--ent_coef", type=float, default=3e-3)
    p.add_argument("--free_bits", type=float, default=1.0)
    p.add_argument("--other_coef", type=float, default=1.0)
    p.add_argument("--plan_other", action="store_true",
                   help="他者予測を計画に使う：予測した相方の行動を想像の中の世界の動きに入れる（other_coef>0が必要）")
    p.add_argument("--move_cost", type=float, default=0.02)
    p.add_argument("--pop", type=int, default=0,
                   help="多相手育ち：役ごとにこの数の個体を用意し、ブロックごとに相方を入れ替えて学習する（0で従来どおり2体）")
    p.add_argument("--ckpt_every", type=int, default=50)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--bench_blocks", type=int, default=20)
    p.add_argument("--focal", default="")
    p.add_argument("--partner_spec", default="random")
    p.add_argument("--eval_blocks", type=int, default=50)
    p.add_argument("--out", default="eval.json")
    p.add_argument("--snapshots", type=lambda x: [int(v) for v in x.split(",")], default=[0, 100, 300, 600],
                   help="学習途中のスナップショットを残すブロック数（カンマ区切り）")
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--title", default="")
    return p.parse_args()


if __name__ == "__main__":
    c = parse()
    if c.plan_other and c.other_coef <= 0:
        raise SystemExit("--plan_other には他者予測ヘッドの学習が必要です（--other_coef を 0 より大きく）")
    {"train": train, "eval": evaluate, "render": render}[c.mode](c)
