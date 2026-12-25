# Transformer 与大语言模型基础

## 1. Transformer 的基本思想

Transformer 由论文《Attention Is All You Need》（2017）提出，完全用注意力机制替代循环和卷积，优点是：

- 序列内任意两个位置可以直接交互，路径长度为 $O(1)$，更擅长建模长距离依赖。
- 训练时可以沿序列维度并行，充分发挥 GPU 算力。
- 结构统一，容易堆叠成大规模预训练模型。

原始 Transformer 是编码器-解码器结构：编码器理解输入序列，解码器自回归生成输出序列。后来分化出三类主流架构：

- 仅编码器（Encoder-only）：BERT、RoBERTa、DeBERTa，适合理解类任务（分类、抽取、检索）。
- 仅解码器（Decoder-only）：GPT 系列、LLaMA、Qwen 等，适合生成与对话，是当前大语言模型主流架构。
- 编码器-解码器（Encoder-Decoder）：T5、BART，适合翻译、摘要等序列到序列任务。

## 2. 自注意力机制（Self-Attention）

给定输入序列的向量表示 $X\in\mathbb{R}^{n\times d}$，通过三个线性变换得到查询 $Q$、键 $K$、值 $V$：

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V$$

缩放点积注意力：

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

- $QK^\top$ 的第 $(i,j)$ 个元素表示位置 $i$ 的查询与位置 $j$ 的键的相似度。
- 除以 $\sqrt{d_k}$ 是为了防止点积随维度增大而过大，导致 softmax 进入饱和区、梯度变小。
- softmax 按行归一化得到注意力权重，再对 $V$ 加权求和。
- 自注意力的计算复杂度与内存随序列长度平方增长（$O(n^2)$），这是长上下文的主要瓶颈之一；FlashAttention、稀疏注意力、线性注意力、滑动窗口等是常见优化方向。

## 3. 多头注意力（Multi-Head Attention）

把 $Q,K,V$ 投影到 $h$ 个子空间，每个头独立计算注意力，再拼接并线性变换：

$$\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W_O$$
$$\mathrm{head}_i=\mathrm{Attention}(QW_{Q_i},KW_{K_i},VW_{V_i})$$

每个头可以学习不同的关注模式（如语法关系、指代关系、局部/全局模式）。多头并不简单等于“更大的单头”，而是提供了多个互补的表示子空间。

## 4. 位置编码

自注意力本身对输入顺序不敏感（置换等变），而语言顺序很重要，因此需要注入位置信息：

- 正弦位置编码（正余弦）：$PE_{(pos,2i)}=\sin(pos/10000^{2i/d})$，$PE_{(pos,2i+1)}=\cos(pos/10000^{2i/d})$。无需训练，可外推到更长序列（有限）。
- 可学习位置嵌入：为每个位置学习一个向量，简单但受最大长度限制。
- 相对位置编码：关注位置之间的相对距离，如 Transformer-XL、T5 的 relative bias。
- RoPE（旋转位置编码）：把位置信息编码为旋转操作，广泛用于 LLaMA、Qwen 等大模型，便于长上下文外推。
- ALiBi：通过线性偏置衰减远距离注意力，不需要位置嵌入。

## 5. Transformer 编码器与解码器

编码器层通常包含：

1. 多头自注意力；
2. 残差连接 + LayerNorm；
3. 前馈网络 FFN：$ \max(0, xW_1+b_1)W_2+b_2$ 或 GELU/SwiGLU，隐藏层维度通常是 $4d$（或更大）；
4. 残差连接 + LayerNorm。

解码器层额外包含：

- 掩码自注意力（Masked Self-Attention）：用因果掩码保证位置 $i$ 只能看到 $\le i$ 的位置，防止训练时偷看未来 token。
- 交叉注意力（Cross-Attention）：查询来自解码器，键和值来自编码器输出。
- 同样有残差、LayerNorm 和 FFN。

掩码有两种：填充掩码（padding mask，忽略补齐的 token）和因果掩码（causal mask，上三角置为 $-\infty$）。残差连接缓解梯度消失，LayerNorm 稳定训练。现代大模型多采用 Pre-LN（先归一化再进入子层）或 RMSNorm，以提升深层训练稳定性。

## 6. 分词（Tokenization）

模型以 token 为输入，常见算法：

- BPE（Byte Pair Encoding）：从字符开始，反复合并高频相邻对；GPT 系列常用。
- WordPiece：按子词合并，BERT 使用；用 ## 表示词内子词。
- SentencePiece：把空格当作特殊符号，语言无关；T5、LLaMA、Qwen 常用。
- Byte-level BPE：以字节为基本单位，能覆盖任意 Unicode 字符，减少 UNK。

分词影响词表大小、序列长度、中文/英文效率与多语言能力。词表大→单 token 信息多但嵌入矩阵大；词表小→序列更长。

## 7. 预训练、微调与对齐

大语言模型训练通常分阶段：

1. 预训练（Pre-training）：在大规模无标注文本上做自监督学习。仅解码器模型用“下一 token 预测”目标：
   $$L=-\sum_t \log p_\theta(x_t\mid x_{<t})$$
   BERT 使用掩码语言模型（MLM）和下一句预测（NSP）。
2. 指令微调（SFT）：用指令-回答数据训练，让模型学会遵循指令、对话格式。
3. 偏好对齐（RLHF/DPO）：让模型输出更符合人类偏好，详见强化学习与对齐文档。
4. 推理优化与部署：量化、剪枝、蒸馏、KV Cache、批处理等。

微调方式：

- 全参数微调：更新全部参数，成本高、易灾难性遗忘。
- 参数高效微调（PEFT）：LoRA 冻结原权重，训练低秩增量 $\Delta W=BA$（$B\in\mathbb{R}^{d\times r}, A\in\mathbb{R}^{r\times k}$，$r\ll \min(d,k)$），显著减少显存；QLoRA 进一步用 4-bit 量化基座。
- 适配器（Adapter）、前缀微调（Prefix Tuning）、提示微调（Prompt Tuning）。

## 8. 大模型关键术语

- 上下文窗口（Context Length）：模型一次能处理的最大 token 数；包括输入与输出。
- KV Cache：自回归推理时缓存历史 token 的键和值，避免每步重复计算，显著降低延迟但占用显存。
- 缩放定律（Scaling Laws）：模型参数量、数据量、计算量与损失之间的幂律关系；说明“更大模型 + 更多数据”在足够算力下能持续降低损失。
- 涌现能力（Emergent Abilities）：某些能力在小模型上不明显，达到一定规模后出现。
- MoE（混合专家）：用门控网络把 token 路由到少数专家，总参数大但每 token 激活参数少；训练与推理需处理负载均衡和通信开销。
- 幻觉（Hallucination）：模型生成看似合理但事实错误/无依据的内容；可通过 RAG、引用来源、工具调用、事实校验与人工审核缓解。
- 思维链（Chain-of-Thought）：显式生成中间推理步骤，提升复杂推理能力；需注意推理过程不一定忠实反映真实计算。
- 温度、Top-k、Top-p：采样策略。温度越低越确定；Top-k 只保留概率最高的 k 个 token；Top-p 保留累计概率达到 p 的最小集合。贪心解码最确定但可能重复、缺乏多样性。

## 9. BERT 与 GPT 的区别

- BERT：仅编码器，双向注意力，训练目标是掩码语言模型（随机遮盖 15% token 预测）和 NSP；擅长理解类任务，不能直接自回归生成，需要任务头微调。
- GPT：仅解码器，因果掩码，自回归逐 token 预测；擅长生成，可通过提示/指令微调完成多种任务。
- T5/BART：编码器-解码器，适合输入到输出的转换任务。

## 10. 常见问题

- 为什么用多头而不是单头？多个子空间可以学习不同关系，表达更丰富。
- 为什么除以 $\sqrt{d_k}$？控制点积方差，避免 softmax 饱和与梯度过小。
- 为什么需要位置编码？自注意力对顺序不敏感。
- 为什么用残差连接？提供恒等路径，缓解梯度消失并让深层网络可训练。
- 为什么 Transformer 比 RNN 快？训练时序列维度可并行。
- 复杂度瓶颈是什么？自注意力 $O(n^2)$；可通过稀疏/线性注意力、FlashAttention、分块、检索等缓解。
- 为什么 LayerNorm 而不是 BatchNorm？序列长度可变、batch 维度统计不稳定，且 LayerNorm 在推理时行为一致。
