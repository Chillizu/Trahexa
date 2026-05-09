# Lambda Labs GPU 部署指南

## 1. 创建实例

1. 登录 https://lambdalabs.com/
2. 选择 **1x A100 80GB** (spot ~$0.50/h)
3. SSH key: 上传你的公钥
4. 启动后记录 IP: `xxx.xxx.xxx.xxx`

## 2. 上传代码

```bash
# 本地执行
rsync -avz --exclude='.git' --exclude='models' --exclude='checkpoints' \
  --exclude='logs' --exclude='data/skills*' --exclude='.venv' \
  /home/Chillizu/Projects/Folunar/ \
  ubuntu@xxx.xxx.xxx.xxx:~/Folunar/

# 或者打包上传
tar czf folunar.tar.gz --exclude='.git' --exclude='models' --exclude='checkpoints' \
  --exclude='logs' --exclude='data/skills*' --exclude='.venv' \
  -C /home/Chillizu/Projects Folunar/
scp folunar.tar.gz ubuntu@xxx.xxx.xxx.xxx:~/
ssh ubuntu@xxx.xxx.xxx.xxx "tar xzf folunar.tar.gz"
```

## 3. 环境安装

```bash
ssh ubuntu@xxx.xxx.xxx.xxx
cd ~/Folunar
python3 scripts/setup_lambda.py
```

## 4. 训练

### 4.1 Phase 1 SFT + GRPO (3B 模型)

```bash
cd ~/Folunar
python3 scripts/train_gpu.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --sft-data data/terminal_sft_extended.jsonl \
  --output checkpoints/sft-grpo-3b-v1 \
  --epochs 10 \
  --grpo-steps 40 \
  --batch 16 \
  --lora-r 16 \
  --lr 1e-4 \
  --fp16 \
  --eval-every 5
```

预期:
- SFT: ~30 分钟
- GRPO 40 steps: ~2-3 小时
- 总时间: ~4 小时
- 成本: ~$2 (spot)

### 4.2 评估

```bash
python3 scripts/eval_model.py \
  --checkpoint checkpoints/sft-grpo-3b-v1/best \
  --model-id Qwen/Qwen2.5-3B-Instruct \
  --samples 5
```

## 5. 下载结果

```bash
# 本地执行
rsync -avz ubuntu@xxx.xxx.xxx.xxx:~/Folunar/checkpoints/ \
  /home/Chillizu/Projects/Folunar/checkpoints/
```

## 6. 清理实例

训练完成后终止实例，避免持续计费。
