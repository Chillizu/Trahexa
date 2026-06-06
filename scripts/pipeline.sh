#!/bin/bash
# Folunar 全自动训练管道
# 训练 → 评估 → 报告 → 通知

LOGFILE="data/train_log.txt"
SUMMARY="data/train_summary.txt"
TRIGGER="data/.train_ready"
EVAL_LOG="data/eval_log.txt"
REPORT="data/final_report.txt"

echo "[pipeline] 等待训练完成..."

# 等待训练进程结束
TRAIN_PID=488901
while kill -0 $TRAIN_PID 2>/dev/null; do
    sleep 30
done

echo "[pipeline] 训练结束于 $(date)" | tee "$SUMMARY"

# 检查训练日志是否有 epoch 输出
EPOCHS=$(grep -c "Epoch" "$LOGFILE" 2>/dev/null || echo "0")
echo "完成 epochs: $EPOCHS" | tee -a "$SUMMARY"
echo "" >> "$SUMMARY"
echo "=== 训练日志最后 30 行 ===" >> "$SUMMARY"
tail -30 "$LOGFILE" >> "$SUMMARY"

# 运行 holdout 评估（只有有epoch输出时才做）
if [ "$EPOCHS" -gt "0" ]; then
    echo "[pipeline] 开始 holdout 评估..."
    # 取最新的 checkpoint
    LATEST_CKPT=$(ls -d checkpoints/student-v1/epoch-* 2>/dev/null | sort -V | tail -1)
    if [ -n "$LATEST_CKPT" ]; then
        echo "[pipeline] 使用 $LATEST_CKPT 评估..."
        cd /home/chillizu/Projects/Folunar_
        source .venv/bin/activate
        sg docker -c "
            OMP_NUM_THREADS=22 python3 -u scripts/eval_model.py \
            --checkpoint $LATEST_CKPT \
            --model-id models/deepseek-local \
            --samples 3" > "$EVAL_LOG" 2>&1
        echo "=== 评估结果 ===" >> "$SUMMARY"
        tail -10 "$EVAL_LOG" >> "$SUMMARY"
    else
        echo "[pipeline] 没有找到 checkpoint，跳过评估" | tee -a "$SUMMARY"
    fi
fi

# 写最终报告
echo "" >> "$SUMMARY"
echo "=== 最终汇总 ===" >> "$SUMMARY"
echo "训练完成时间: $(date)" >> "$SUMMARY"
echo "日志文件: $LOGFILE" >> "$SUMMARY"
echo "评估日志: $EVAL_LOG" >> "$SUMMARY"

# 触发标记（我下次看到就知道训练结束了）
echo "ready" > "$TRIGGER"

# 桌面通知
notify-send -u critical -t 0 \
    "🎉 Folunar 训练完成！" \
    "训练已结束，回来找我看看结果吧！"

echo "[pipeline] ✅ 全部完成！" | tee -a "$SUMMARY"
