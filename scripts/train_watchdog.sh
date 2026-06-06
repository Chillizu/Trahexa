#!/bin/bash
# 15分钟间隔训练监控
# 训练完 → 评估 → 写标记文件

TRAIN_PID=488904
LOGFILE="data/train_log.txt"
TRIGGER="data/.train_ready"

echo "[watchdog] 开始监控训练 PID=$TRAIN_PID，每15分钟检查一次"

while kill -0 $TRAIN_PID 2>/dev/null; do
    sleep 900  # 15分钟
    # 检查训练还在不在，同时看日志有没有新输出
    NOW=$(date "+%H:%M")
    echo "[watchdog] $NOW 训练还在跑..."
done

echo "[watchdog] 训练结束于 $(date)"

# 等待日志写完成
sleep 30

# 输出摘要
{
    echo "=== 训练完成报告 ==="
    echo "时间: $(date)"
    echo "日志: $LOGFILE"
    echo ""
    echo "--- 最后 30 行日志 ---"
    tail -30 "$LOGFILE"
    echo ""
    echo "--- 检查点 ---"
    ls -d checkpoints/student-v1/epoch-* 2>/dev/null | sort -V
} > data/train_summary.txt

# 触发标记
echo "ready" > "$TRIGGER"

# 桌面通知
notify-send -u critical -t 0 \
    "🎉 Folunar 训练完成！" \
    "训练已结束，来找我检查结果吧！"

echo "[watchdog] ✅ 完成！标记文件已写入"
