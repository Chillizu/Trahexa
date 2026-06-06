#!/bin/bash
# 智能闹钟：训练进程结束 OR CPU 连续低 → 弹通知
# 用法: bash scripts/smart_alarm.sh <PID> <label>

TRAIN_PID=$1
LABEL="${2:-训练}"
LOG="$HOME/Projects/Folunar_/data/alarm_log.txt"

echo "[alarm] 监控 PID=$TRAIN_PID ($LABEL) 开始于 $(date)" | tee "$LOG"

# 参数
CHECK_INTERVAL=30        # 每 30 秒检查一次
LOW_CPU_THRESHOLD=10     # CPU < 10% 视为"可能结束了"
LOW_COUNT_REQUIRED=6     # 连续 6 次低于阈值 = 真结束了
MAX_WAIT=14400           # 硬上限 4 小时

low_count=0
elapsed=0

while [ $elapsed -lt $MAX_WAIT ]; do
    # 检查进程是否还活着
    if ! kill -0 $TRAIN_PID 2>/dev/null; then
        echo "[alarm] ✅ 进程已结束！于 $(date)" | tee -a "$LOG"
        notify-send -u critical -t 0 "🎉 $LABEL 完成！" "进程已结束，来检查结果吧～"
        exit 0
    fi
    
    # 检查 CPU 使用率
    CPU=$(ps -p $TRAIN_PID -o %cpu --no-headers 2>/dev/null | cut -d. -f1)
    CPU=${CPU:-0}
    
    if [ "$CPU" -lt "$LOW_CPU_THRESHOLD" ]; then
        low_count=$((low_count + 1))
        echo "[alarm] CPU=${CPU}% (低 $low_count/$LOW_COUNT_REQUIRED)" >> "$LOG"
    else
        low_count=0
    fi
    
    if [ "$low_count" -ge "$LOW_COUNT_REQUIRED" ]; then
        echo "[alarm] ✅ CPU 连续 ${LOW_COUNT_REQUIRED} 次低于 ${LOW_CPU_THRESHOLD}%，于 $(date)" | tee -a "$LOG"
        notify-send -u critical -t 0 "🎉 $LABEL 似乎完成了！" "CPU 已空闲一段时间，来检查一下吧～"
        exit 0
    fi
    
    sleep $CHECK_INTERVAL
    elapsed=$((elapsed + CHECK_INTERVAL))
done

echo "[alarm] ⏰ 硬超时 $MAX_WAIT 秒到了，于 $(date)" | tee -a "$LOG"
notify-send -u critical -t 0 "⏰ $LABEL 超时" "硬超时 $MAX_WAIT 秒，来看看什么情况"
