def main():
    from pathlib import Path

    import pandas as pd

    root = Path("results/rd11")
    s = pd.read_csv(root / "matched.csv")
    p = pd.read_csv(root / "paired.csv")
    d = pd.read_csv(root / "trials.csv")
    m = pd.read_csv(root / "matched_trials.csv")
    l = [
        "# JointKV 固定 R+D=11 的分配实验",
        "",
        "在 14B、8192 输入、batch 1 的 512 MiB 增量预算下，R9/D2 每步比 R10/D1 多读约 32 MiB，也多写约 32 MiB。额外预取让更多拷贝与内核同时发生，未覆盖的拷贝减少，足以抵消内核变慢和流量增加。继续把 D 增到 3 时，等待进一步减少，但未覆盖的拷贝几乎没变。五个候选中 D=2 的延迟中位数最低，现有重复不足以把它和 D=3 清晰区分。",
        "",
        "![各负载对照](sweep.png)",
        "",
        "## 计时与机制分解",
        "",
        "下表按每轮先求步均值再取轮次中位数。R9/D1 是额外控制组，不参与五选一。TPOT 与峰值来自无 profiler 运行，峰值取各次最大活跃增量。重叠率、内核并集、未覆盖拷贝、活动间隙及等待来自独立 Nsight 运行。时间为 ms/step，流量为 MiB/step。B 为 batch。",
    ]
    for work, g in s.groupby("work"):
        v = g.iloc[0]
        l += [
            "",
            f"### {work}（参数量十亿、输入 token 数、batch）",
            "",
            f"预算 {v.budget:.0f} MiB。每配置计时 {v.n_time:.0f} 轮，轨迹 {v.n_trace:.0f} 轮。",
            "",
            "|R/D|TPOT|峰值增量 MiB|H2D|D2H|重叠率|内核|未覆盖拷贝|间隙|等待|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in g.itertuples():
            l.append(
                f"|{r.R}/{r.D}|{r.tpot:.2f}|{r.delta:.2f}|{r.h2d_MiB:.1f}|{r.d2h_MiB:.1f}|{r.overlap_pct:.2f}%|{r.kernel_ms:.2f}|{r.exposed_ms:.2f}|{r.gap_ms:.2f}|{r.wait_ms:.2f}|"
            )
        a = p[(p.work == work) & (p.kind == "time") & (p.change == "10/1 to 9/2")].iloc[0]
        win = g[g.R + g.D == 11].sort_values("tpot").iloc[0]
        l += [
            "",
            f"最低中位数为 R{win.R:.0f}/D{win.D:.0f}。R9/D2 相对 R10/D1 在 {a.negative}/{a.n} 轮更快，轮内差值中位数为 {a['median']:+.2f} ms，配对 bootstrap 95% 区间 [{a.low:.2f}, {a.high:.2f}]。区间只描述这批重复。",
        ]
    l += [
        "",
        "## 如何解释 14B、8K、B1 的反转",
        "",
        "![Nsight](timeline.png)",
        "",
        "第一条同频轨迹的第二步起始 220 ms，三个轨道均来自 CUPTI 的真实起止时间。全步统计使用全部轨迹。",
        "",
        "1. 额外对照将两项变化拆开。先保持 D=1，把 R 从 10 降到 9，无 profiler 轮内平均慢 23.81 ms。随后固定 R=9 及同一批层编号，将 D 从 1 增至 2，平均快 70.43 ms。净变化为 −46.62 ms。第一项同时改变均匀分布的具体层编号，不能解释为单独移去某一层。",
        "",
        "2. Nsight 中每步观察窗口等于内核时间并集 + 未被内核覆盖的 H2D/D2H 时间 + 其他独占活动 + 未见活动间隙。对 R9/D2 减 R10/D1，四轮配对均值分别为 +36.51、−86.75、约 0、−1.11 ms，合计 −51.35 ms。拷贝并集本身变化 +1.03 ms，其中与内核同时执行的时间增加 87.78 ms。这里用均值保证可加，不能直接相减独立中位数。",
        "",
        "3. 同一对比中，按内核短名分类的 GEMM 执行时间平均增加 26.3 ms，flash_fwd 增加 7.4 ms，CatArray 拼接减少 2.4 ms。这与并发时可能存在资源争用相容，但没有显存控制器计数器来锁定原因。内核分类时间分别求并集，组间可能重叠。",
        "",
        "4. 从 D=2 到 D=3，计算流等待中位数从 34.32 降至 1.14 ms，未覆盖拷贝约为 245 ms，内核中位时间上升。继续减少事件等待不保证缩短总时间。优化时应比较预计节约的未覆盖拷贝与新增的内核及间隙成本，优先测首次接近拐点的窗口。该规则用于诊断，尚未作为预测器验证。",
        "",
        "## 链路和计算强度",
        "",
        "设备为 RTX 3080 Ti Laptop 16 GiB，匹配组均观测到 PCIe Gen4 ×8。以下为 R10/D1 到 R9/D2 的实际拷贝有效速率，单位十进制 GB/s。分母为对应方向 GPU 拷贝事件的时间并集，包含竞争影响，不等于独立测得的 PCIe 容量。",
        "",
        "|负载|H2D|D2H|内核 ms|重叠率变化百分点|",
        "|---|---:|---:|---:|---:|",
    ]
    for work, g in s.groupby("work"):
        a = g[g.R == 10].iloc[0]
        b = g[(g.R == 9) & (g.D == 2)].iloc[0]
        l.append(
            f"|{work}|{a.h2d_GBs:.2f} → {b.h2d_GBs:.2f}|{a.d2h_GBs:.2f} → {b.d2h_GBs:.2f}|{a.kernel_ms:.1f} → {b.kernel_ms:.1f}|{b.overlap_pct - a.overlap_pct:+.2f}|"
        )
    l += [
        "",
        "五个负载均以 R9/D2 的 TPOT 中位数最低，但没有证据表明最优距离在这些负载间发生了确定的改变。Llama 8B 仅 3/5 轮快于 R10/D1，区间跨零。4K×2 与 8K×1 每层初始 KV 同为 32 MiB。前者 D=1 的重叠率已达 98.1%，D=2 为 97.8%，profile 下延迟排序与独立计时相反，不能沿用 8K 单请求的机制解释。4K×2 中 D=2 与 D=4 的中位数只差 3.5 ms。batch 2 的实际计算路径和内核耗时都不同。单卡、单链路数据无法估计跨 PCIe 代际的带宽阈值或证明跨 GPU 复现。不同模型同时改变了层数、KV 头数和计算负载。",
        "",
        "## 复核与限制",
        "",
        f"成功落盘 {len(d)} 条独立试验，主表纳入 {len(m)} 条，其中计时 {sum(m.kind == 'time')} 条、轨迹 {sum(m.kind == 'trace')} 条。其余因整轮时钟条件未满足而留在 trials.csv。全部试验均在对应预算内，同负载生成前缀一致。Nsight 的 H2D 和 D2H 字节与管理器计数逐次核对。前缀比较只验证配置之间的生成一致性。",
        "",
        "每次随机顺序执行五项分配和一个控制组。每次均从真实 LongBench 测试快照重新恢复。14B 使用上轮快照，7B 与 8B 现场完成真实预填充。FP16 KV、NF4 权重、SDPA、固定 uniform 规则，关闭自适应。计时每次 7 次解码前向，Nsight 每次 4 次，均逐步同步，不含快照恢复、首 token 和预填充。各配置预热两步，plateau 补测另用真实模型持续预热 150 秒。同一随机种子在相同轮次重复排序。14B、8K 的计时和轨迹跨一次 WSL 重启，以同频条件匹配，仍有时间段混杂。实际常驻编号在 trials.csv 的 layers 列。",
        "",
        "每 200 ms 采样。主表采用事后同频筛选，只保留六项全部各有至少三次样本、每个样本核心与显存均为 810 MHz 的完整轮次。未锁频，无法排除采样间的波动。这是本机低频工作区，不代表正常高频表现。计时和轨迹来自不同进程和时段，不能逐步相减。每组复用固定文本，置信区间按轮次重采样一万次，不能外推到新请求。",
        "",
        "重叠率 = 拷贝并集与内核并集的交集 / 拷贝并集。间隙为 NVTX 窗口中没有捕获到 kernel、memcpy 或 memset 的时间，只是当前进程的空闲代理。wait_ms 是计算流 wait_event 前后 CUDA 事件的间隔，包含可能的调度空隙。stream_wait_ms、event_sync_ms、context_sync_ms 分别是同步记录的主机调用区间并集，不能相加或当成 GPU 阻塞时间。详见 matched.csv。",
        "",
        "WSL 重启导致早期 batch 2 试验中断，另有 Nsight 启动超时及预热 OOM，失败日志随原始记录保留，未记为零速。成功试验用不同名称独立重跑。脚本 src/jointkv/analysis/rd11.py、rd11_report.py、rd11_detail.py、rd11_notes.py 按序执行可重建结果。原始 Nsight 和 SQLite 仅保留在本机。",
    ]
    (root / "REPORT.md").write_text("\n".join(l) + "\n")


if __name__ == "__main__":
    main()
