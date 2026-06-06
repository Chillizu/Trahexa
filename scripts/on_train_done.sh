#!/bin/bash
# 训练完成后的处理脚本
# 会在训练结束后被触发

LOGFILE="data/train_log.txt"
SUMMARY="data/train_summary.txt"
TRIGGER="data/.train_ready"

echo "=== 训练完成摘要 ===" > "$SUMMARY"
echo "时间: $(date)" >> "$SUMMARY"
echo "最后 20 行日志:" >> "$SUMMARY"
tail -20 "$LOGFILE" >> "$SUMMARY"

# 写一个触发文件，下次我回话时自动检查
echo "ready" > "$TRIGGER"

# 桌面通知
notify-send -u critical -t 0 \
  "🎉 Folunar 训练完成！" \
  "训练结束了，来检查结果吧！"
