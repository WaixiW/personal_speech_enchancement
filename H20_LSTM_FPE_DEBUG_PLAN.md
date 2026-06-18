# H20 LSTM 训练 Floating Point Exception 排查计划

## 背景现象

当前训练的是一个 LSTM-based 6-channel 音频模型，输入音频长度约 8s，模型包含 6 层 LSTM。之前只训练约 1M 参数量的 decoder 时，冻结 backbone 和 encoder，batch size 可以到 8，单卡显存稳定约 50G；batch size 提高到 10 时会出现 `Floating point exception`。

现在冻结 encoder 和前 4 层 LSTM，只训练后 2 层 LSTM 和 decoder，训练参数约 2M，但 batch size 为 1 时也会出现 `Floating point exception`。当设置 `torch.backends.cudnn.enabled = False` 后，训练可以继续，显存可占用到约 90%，但速度异常缓慢。

基于这些现象，当前判断是：问题不是普通 CUDA OOM，也不是单纯由 trainable 参数量决定，而更可能是 H20 + 当前 PyTorch/cuDNN + LSTM backward + 长序列音频 shape 组合触发了 cuDNN RNN 的异常路径。

## 核心判断

1. `Floating point exception` 很可能来自 cuDNN LSTM backward，而不是常规显存不足。
2. decoder-only 阶段能用 batch size 8，并不代表训练 LSTM 时也能稳定，因为 decoder-only 不需要对 LSTM 权重做 backward。
3. 关闭 cuDNN 后可以训练，基本说明 PyTorch fallback 路径是可行的，问题集中在 cuDNN RNN kernel 或其 workspace/reserve buffer 路径。
4. 仅设置前 4 层 LSTM 参数 `requires_grad=False` 不够，冻结部分 forward 仍可能参与 autograd 图构建并保存中间激活。
5. 冻结的 encoder 和前 4 层 LSTM 应该显式包在 `torch.no_grad()` 中，并在冻结块输出处执行 `detach()`。

## 优先级最高的修改

### 1. 冻结部分使用 no_grad 和 detach

如果 encoder 和前 4 层 LSTM 都不需要训练，并且不需要梯度传回这些模块，forward 应该改成类似结构：

```python
with torch.no_grad():
    x = encoder(x)
    for i in range(4):
        x, hidden = lstm_layers[i](x, hidden)

x = x.detach()
if hidden is not None:
    hidden = detach_hidden(hidden)

for i in range(4, 6):
    x, hidden = lstm_layers[i](x, hidden)

out = decoder(x)
```

hidden state 也需要 detach，可以使用类似工具函数：

```python
def detach_hidden(hidden):
    if hidden is None:
        return None
    if isinstance(hidden, torch.Tensor):
        return hidden.detach()
    return tuple(detach_hidden(h) for h in hidden)
```

预期结果：

- 显存占用明显下降。
- 训练速度相比全局关闭 cuDNN 有改善。
- 如果 FPE 仍存在，说明主要问题在后 2 层 trainable LSTM 的 cuDNN backward 路径。

### 2. 只对 trainable LSTM 局部关闭 cuDNN

不要全局关闭 cuDNN。优先保留冻结 encoder、冻结 LSTM、decoder、conv 等模块使用 cuDNN，只在后 2 层 trainable LSTM 处关闭 cuDNN：

```python
with torch.no_grad():
    x = encoder(x)
    for i in range(4):
        x, hidden = lstm_layers[i](x, hidden)

x = x.detach()
hidden = detach_hidden(hidden)

with torch.backends.cudnn.flags(enabled=False):
    for i in range(4, 6):
        x, hidden = lstm_layers[i](x, hidden)

out = decoder(x)
```

预期结果：

- 避免 cuDNN LSTM backward 的 FPE。
- 相比 `torch.backends.cudnn.enabled = False` 全局关闭，速度更快。
- 如果仍然很慢，说明主要耗时来自后 2 层 LSTM 的 fallback backward，本身序列太长。

## 分阶段实验计划

### 实验 A：确认问题是否在 backward

操作：

1. 保持原模型和 batch size 不变。
2. 只跑 forward，不执行 `loss.backward()`。
3. 检查是否仍出现 FPE。

判断：

- forward 不崩，backward 崩：问题基本在 LSTM backward 或 loss backward 路径。
- forward 也崩：需要检查输入数据、STFT、normalization、online mixing 是否产生 NaN/Inf 或非法 shape。

### 实验 B：确认是否是 cuDNN LSTM backward

操作：

1. 只在后 2 层 trainable LSTM 中关闭 cuDNN。
2. 其他模块保持 cuDNN 开启。

判断：

- 能训练：根因基本锁定为 cuDNN LSTM backward。
- 仍崩：继续检查数据 NaN/Inf、loss、STFT/iSTFT、hidden state shape。

### 实验 C：比较 requires_grad=False 与 no_grad + detach

操作：

1. 方案 1：只设置前 4 层 LSTM `requires_grad=False`。
2. 方案 2：前 4 层 LSTM forward 包 `torch.no_grad()`，输出 `detach()`。
3. 对比显存、速度、是否 FPE。

判断：

- 方案 2 显存明显降低：说明之前冻结部分仍在构建 autograd 图。
- 方案 2 仍 FPE：FPE 更可能来自后 2 层 trainable LSTM。

### 实验 D：逐层 unfreeze

操作：

1. 只训练 decoder。
2. 训练最后 1 层 LSTM + decoder。
3. 训练最后 2 层 LSTM + decoder。

每一步分别测试：

- cuDNN 开启。
- 只在 trainable LSTM 关闭 cuDNN。

判断：

- 最后 1 层能用 cuDNN，最后 2 层不能：触发条件与 trainable LSTM 层数、reserve buffer 或 hidden state 规模有关。
- 最后 1 层也不能用 cuDNN：当前 shape 下任意 LSTM backward 都可能触发 H20/cuDNN 问题。

### 实验 E：缩短序列长度

操作：

1. 保持模型和 batch size 不变。
2. 将 8s 音频改为 4s 或 2s。
3. 测试 cuDNN LSTM backward 是否恢复正常。

判断：

- 短序列可以跑：触发因素主要是 time length。
- 短序列仍 FPE：可能是环境、cuDNN 版本、LSTM shape 或 hidden state 布局问题。

### 实验 F：梯度累积替代大 batch

如果 batch size 由于 cuDNN 或显存限制无法提高，可以使用 micro-batch + gradient accumulation：

```python
accum_steps = 8

optimizer.zero_grad()
for step, batch in enumerate(loader):
    loss = model_forward_and_loss(batch)
    loss = loss / accum_steps
    loss.backward()

    if (step + 1) % accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

目标：

- 保持单次 backward 的 LSTM 序列和 batch 压力较小。
- 用累积步数模拟更大的有效 batch size。

## 额外检查项

### 1. 检查输入是否有 NaN、Inf、静音

在模型 forward 开始处临时加入：

```python
assert torch.isfinite(mixture).all(), "mixture has NaN/Inf"
assert torch.isfinite(target).all(), "target has NaN/Inf"

mix_std = mixture.std(dim=-1)
assert mix_std.min() > 1e-8, "silent or near-silent mixture"
```

如果有 enrollment/audio reference，也做同样检查。

### 2. normalization 必须 clamp

所有音频按 std 归一化的位置都应避免除 0：

```python
std = x.std(dim=-1, keepdim=True).clamp(min=1e-8)
x = x / std
```

### 3. LSTM flatten_parameters

在模型移动到 GPU 后，可以尝试：

```python
for m in model.modules():
    if isinstance(m, torch.nn.LSTM):
        m.flatten_parameters()
```

这有时能避免 cuDNN RNN 权重布局异常或低效路径。

### 4. 冻结模块切换到 eval

冻结的 encoder 和前 4 层 LSTM 建议设为 eval：

```python
encoder.eval()
for i in range(4):
    lstm_layers[i].eval()
```

如果 LSTM 使用 dropout，eval 可以避免冻结层输出在训练过程中随机变化。

### 5. 启用同步调试日志

启动时加入：

```bash
CUDA_LAUNCH_BLOCKING=1 TORCH_SHOW_CPP_STACKTRACES=1 python train.py ...
```

如果使用多卡，也建议先单卡复现，避免多卡日志干扰：

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 TORCH_SHOW_CPP_STACKTRACES=1 python train.py ...
```

## 推荐执行顺序

1. 加入输入 NaN/Inf/静音检查，排除 online synthesis 数据异常。
2. 将冻结 encoder 和前 4 层 LSTM forward 包进 `torch.no_grad()`，并在输出处 `detach()`。
3. 保持 cuDNN 全局开启，只对后 2 层 trainable LSTM 局部关闭 cuDNN。
4. 测试 batch size 1 是否稳定训练，并记录速度和显存。
5. 逐层 unfreeze：decoder only、最后 1 层 LSTM、最后 2 层 LSTM。
6. 测试 8s、4s、2s 输入长度，判断 time length 是否是主要触发因素。
7. 如果必须关闭 trainable LSTM 的 cuDNN，则使用 chunk training 或 gradient accumulation 改善吞吐。
8. 如果长期需要训练 LSTM，考虑更换 PyTorch/cuDNN/NVIDIA driver 组合，或将 LSTM 替换为更稳定的实现路径。

## 当前最可能的结论

当前现象最符合以下解释：

decoder-only 阶段虽然显存只占约 50G，但没有触发 LSTM 权重的 cuDNN backward；当 unfreeze 后 2 层 LSTM 后，即使 batch size 降到 1，也会进入 cuDNN LSTM backward 的高开销路径，并在 H20 当前软件栈下触发 `Floating point exception`。全局关闭 cuDNN 可以绕过异常，但会严重降低速度。因此更合理的方案是：冻结部分使用 `no_grad + detach`，只对 trainable LSTM 局部禁用 cuDNN，并通过逐层 unfreeze、缩短序列和梯度累积继续定位性能与稳定性的平衡点。
