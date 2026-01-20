# 使用 VBench 1.0 测试 wan2.1 模型完整指南

## 前提条件

- ✅ VBench 1.0 已安装
- ✅ wan2.1 模型权重已准备
- ✅ 已安装所有必要的依赖包

## 步骤概览

1. **准备视频数据**：使用 wan2.1 生成视频
2. **组织视频文件**：按照 VBench 标准格式组织视频
3. **运行评估**：执行 VBench 评估脚本
4. **查看结果**：检查评估结果

---

## 详细步骤

### 步骤 1: 准备视频数据

#### 1.1 获取 VBench 标准 Prompt 列表

VBench 1.0 使用标准 prompt 列表进行评估，这些 prompt 定义在 `vbench/VBench_full_info.json` 文件中。

**查看所有 prompt**:
```bash
# 查看 JSON 文件中的 prompt 列表
python -c "import json; data = json.load(open('vbench/VBench_full_info.json')); print(f'Total prompts: {len(data)}')"
```

#### 1.2 使用 wan2.1 生成视频

对于每个 prompt，需要生成 **5 个视频**（index 从 0 到 4）。

**视频命名格式**:
```
{prompt}-{index}.mp4
```

例如，如果 prompt 是 `"a cat walking on the street"`，则视频文件应该命名为：
- `a cat walking on the street-0.mp4`
- `a cat walking on the street-1.mp4`
- `a cat walking on the street-2.mp4`
- `a cat walking on the street-3.mp4`
- `a cat walking on the street-4.mp4`

**注意事项**:
- prompt 中的特殊字符可能需要处理（如引号、逗号等）
- 视频格式必须是 `.mp4` 或 `.gif`
- 建议视频分辨率统一，避免评估时的预处理问题

#### 1.3 生成脚本示例

创建一个 Python 脚本来批量生成视频：

```python
import json
import os
from pathlib import Path

# 加载 VBench prompt 列表
with open('vbench/VBench_full_info.json', 'r') as f:
    prompts_data = json.load(f)

# 选择要评估的维度
target_dimension = "subject_consistency"  # 修改为你想要的维度

# 提取该维度的所有 prompt
target_prompts = []
for item in prompts_data:
    if target_dimension in item['dimension']:
        target_prompts.append(item['prompt_en'])

print(f"找到 {len(target_prompts)} 个 {target_dimension} 维度的 prompt")

# 创建输出目录
output_dir = f"./wan2.1_videos/{target_dimension}"
os.makedirs(output_dir, exist_ok=True)

# 为每个 prompt 生成 5 个视频
for prompt in target_prompts:
    for idx in range(5):
        video_name = f"{prompt}-{idx}.mp4"
        video_path = os.path.join(output_dir, video_name)

        # TODO: 在这里调用 wan2.1 生成视频
        # 示例伪代码：
        # video = wan2.1.generate(prompt=prompt, seed=idx)
        # video.save(video_path)

        print(f"生成: {video_path}")
```

---

### 步骤 2: 组织视频文件

#### 2.1 文件夹结构

根据 `dimension_to_folder.json`，不同维度对应不同的文件夹名称：

```json
{
    "subject_consistency": "subject_consistency",
    "background_consistency": "scene",
    "aesthetic_quality": "overall_consistency",
    "imaging_quality": "overall_consistency",
    "object_class": "object_class",
    "multiple_objects": "multiple_objects",
    "color": "color",
    "spatial_relationship": "spatial_relationship",
    "scene": "scene",
    "temporal_style": "temporal_style",
    "overall_consistency": "overall_consistency",
    "human_action": "human_action",
    "temporal_flickering": "temporal_flickering",
    "motion_smoothness": "subject_consistency",
    "dynamic_degree": "subject_consistency",
    "appearance_style": "appearance_style"
}
```

**推荐的文件夹结构**:
```
wan2.1_videos/
├── subject_consistency/
│   ├── a cat walking on the street-0.mp4
│   ├── a cat walking on the street-1.mp4
│   └── ...
├── scene/
│   ├── A tranquil tableau of alley-0.mp4
│   └── ...
├── human_action/
│   └── ...
└── ...
```

#### 2.2 批量组织脚本

```python
import json
import os
import shutil
from pathlib import Path

# 加载维度到文件夹的映射
with open('dimension_to_folder.json', 'r') as f:
    dim_to_folder = json.load(f)

# 源目录（wan2.1 生成的视频）
source_dir = "./wan2.1_videos/raw"

# 目标目录
target_base = "./wan2.1_videos/organized"

# 加载 prompt 数据
with open('vbench/VBench_full_info.json', 'r') as f:
    prompts_data = json.load(f)

# 为每个维度创建文件夹并组织视频
for item in prompts_data:
    dimensions = item['dimension']
    prompt = item['prompt_en']

    for dim in dimensions:
        folder_name = dim_to_folder.get(dim, dim)
        target_dir = os.path.join(target_base, folder_name)
        os.makedirs(target_dir, exist_ok=True)

        # 复制 5 个视频文件
        for idx in range(5):
            source_file = os.path.join(source_dir, f"{prompt}-{idx}.mp4")
            target_file = os.path.join(target_dir, f"{prompt}-{idx}.mp4")

            if os.path.exists(source_file):
                shutil.copy2(source_file, target_file)
                print(f"复制: {source_file} -> {target_file}")
```

---

### 步骤 3: 运行评估

#### 3.1 评估单个维度

**基本命令**:
```bash
python evaluate.py \
    --videos_path ./wan2.1_videos/organized/subject_consistency \
    --dimension subject_consistency \
    --output_path ./evaluation_results/wan2.1
```

**参数说明**:
- `--videos_path`: 视频文件夹路径
- `--dimension`: 要评估的维度（可以指定多个）
- `--output_path`: 结果保存路径
- `--full_json_dir`: VBench_full_info.json 路径（默认使用项目中的）
- `--load_ckpt_from_local`: 如果模型权重在本地，设置为 `True`
- `--mode`: 评估模式，默认 `vbench_standard`

#### 3.2 评估多个维度

**方法 1: 逐个评估**
```bash
# 评估 subject_consistency
python evaluate.py \
    --videos_path ./wan2.1_videos/organized/subject_consistency \
    --dimension subject_consistency \
    --output_path ./evaluation_results/wan2.1

# 评估 background_consistency
python evaluate.py \
    --videos_path ./wan2.1_videos/organized/scene \
    --dimension background_consistency \
    --output_path ./evaluation_results/wan2.1

# ... 继续其他维度
```

**方法 2: 批量评估脚本**

创建 `evaluate_wan2.1.sh`:

```bash
#!/bin/bash

# 定义维度列表
dimensions=(
    "subject_consistency"
    "background_consistency"
    "aesthetic_quality"
    "imaging_quality"
    "object_class"
    "multiple_objects"
    "color"
    "spatial_relationship"
    "scene"
    "temporal_style"
    "overall_consistency"
    "human_action"
    "temporal_flickering"
    "motion_smoothness"
    "dynamic_degree"
    "appearance_style"
)

# 维度到文件夹的映射
declare -A folders=(
    ["subject_consistency"]="subject_consistency"
    ["background_consistency"]="scene"
    ["aesthetic_quality"]="overall_consistency"
    ["imaging_quality"]="overall_consistency"
    ["object_class"]="object_class"
    ["multiple_objects"]="multiple_objects"
    ["color"]="color"
    ["spatial_relationship"]="spatial_relationship"
    ["scene"]="scene"
    ["temporal_style"]="temporal_style"
    ["overall_consistency"]="overall_consistency"
    ["human_action"]="human_action"
    ["temporal_flickering"]="temporal_flickering"
    ["motion_smoothness"]="subject_consistency"
    ["dynamic_degree"]="subject_consistency"
    ["appearance_style"]="appearance_style"
)

# 视频基础路径
base_path="./wan2.1_videos/organized/"

# 输出路径
output_path="./evaluation_results/wan2.1"

# 遍历每个维度
for dimension in "${dimensions[@]}"; do
    folder=${folders[$dimension]}
    videos_path="${base_path}${folder}"

    echo "=========================================="
    echo "评估维度: $dimension"
    echo "视频路径: $videos_path"
    echo "=========================================="

    # 检查视频文件夹是否存在
    if [ ! -d "$videos_path" ]; then
        echo "警告: 视频文件夹不存在: $videos_path"
        continue
    fi

    # 运行评估
    python evaluate.py \
        --videos_path "$videos_path" \
        --dimension "$dimension" \
        --output_path "$output_path"

    echo ""
done

echo "所有维度评估完成！"
```

**执行脚本**:
```bash
chmod +x evaluate_wan2.1.sh
./evaluate_wan2.1.sh
```

#### 3.3 使用多 GPU 评估

如果有多张 GPU，可以使用分布式评估加速：

```bash
torchrun --nproc_per_node=4 evaluate.py \
    --videos_path ./wan2.1_videos/organized/subject_consistency \
    --dimension subject_consistency \
    --output_path ./evaluation_results/wan2.1
```

#### 3.4 评估自定义视频（Custom Input 模式）

如果只想评估部分视频，可以使用 `custom_input` 模式：

**支持的维度**:
- `subject_consistency`
- `background_consistency`
- `motion_smoothness`
- `dynamic_degree`
- `aesthetic_quality`
- `imaging_quality`

**命令示例**:
```bash
python evaluate.py \
    --videos_path ./wan2.1_videos/custom \
    --dimension subject_consistency \
    --mode custom_input \
    --output_path ./evaluation_results/wan2.1
```

**注意**: 在 `custom_input` 模式下，视频文件名会被用作 prompt。例如，如果视频文件名为 `a cat walking.mp4`，则 prompt 会被识别为 `"a cat walking"`。

---

### 步骤 4: 查看结果

#### 4.1 结果文件位置

评估结果保存在 `--output_path` 指定的目录中：

```
evaluation_results/wan2.1/
├── results_2024-01-01-12:00:00_full_info.json    # 评估元数据
└── results_2024-01-01-12:00:00_eval_results.json # 评估结果
```

#### 4.2 结果文件格式

`*_eval_results.json` 文件格式示例：

```json
{
    "subject_consistency": [
        0.85,  // 总体分数
        [
            {
                "video_path": "path/to/video1.mp4",
                "video_results": 0.9,
                ...
            },
            ...
        ]
    ],
    "background_consistency": [...],
    ...
}
```

#### 4.3 查看结果脚本

```python
import json
import os

# 结果文件路径
result_file = "./evaluation_results/wan2.1/results_2024-01-01-12:00:00_eval_results.json"

# 加载结果
with open(result_file, 'r') as f:
    results = json.load(f)

# 打印每个维度的分数
print("=" * 50)
print("wan2.1 模型 VBench 1.0 评估结果")
print("=" * 50)

for dimension, result in results.items():
    if isinstance(result, list) and len(result) > 0:
        score = result[0]
        print(f"{dimension:25s}: {score:.4f}")
    else:
        print(f"{dimension:25s}: N/A")

print("=" * 50)
```

#### 4.4 计算总分

VBench 1.0 通常计算以下聚合分数：
- **Quality Score**: 质量相关维度的平均分
- **Semantic Score**: 语义相关维度的平均分
- **Total Score**: 所有维度的平均分

**计算脚本**:
```python
import json

# 加载结果
with open("./evaluation_results/wan2.1/results_2024-01-01-12:00:00_eval_results.json", 'r') as f:
    results = json.load(f)

# 定义维度分类
quality_dims = [
    "subject_consistency", "background_consistency",
    "aesthetic_quality", "imaging_quality"
]

semantic_dims = [
    "object_class", "multiple_objects", "color",
    "spatial_relationship", "scene", "human_action"
]

temporal_dims = [
    "temporal_style", "overall_consistency",
    "temporal_flickering", "motion_smoothness",
    "dynamic_degree", "appearance_style"
]

# 计算分数
def get_score(dimension):
    result = results.get(dimension, [])
    if isinstance(result, list) and len(result) > 0:
        return result[0]
    return None

quality_scores = [get_score(dim) for dim in quality_dims if get_score(dim) is not None]
semantic_scores = [get_score(dim) for dim in semantic_dims if get_score(dim) is not None]
temporal_scores = [get_score(dim) for dim in temporal_dims if get_score(dim) is not None]

all_scores = quality_scores + semantic_scores + temporal_scores

# 计算平均值
quality_avg = sum(quality_scores) / len(quality_scores) if quality_scores else 0
semantic_avg = sum(semantic_scores) / len(semantic_scores) if semantic_scores else 0
temporal_avg = sum(temporal_scores) / len(temporal_scores) if temporal_scores else 0
total_avg = sum(all_scores) / len(all_scores) if all_scores else 0

print(f"Quality Score:    {quality_avg:.4f}")
print(f"Semantic Score:  {semantic_avg:.4f}")
print(f"Temporal Score:  {temporal_avg:.4f}")
print(f"Total Score:     {total_avg:.4f}")
```

---

## 常见问题

### Q1: 视频文件命名格式要求？

**A**: 对于 `vbench_standard` 模式，视频文件必须命名为 `{prompt}-{index}.mp4`，其中：
- `{prompt}` 必须与 `VBench_full_info.json` 中的 `prompt_en` 完全匹配
- `{index}` 必须是 0-4 的整数
- 文件扩展名必须是 `.mp4` 或 `.gif`

### Q2: 某些维度评估失败？

**A**: 检查以下几点：
1. 视频文件是否存在于正确的文件夹中
2. 视频文件命名是否正确
3. 该维度是否需要额外的辅助信息（如 `object_class` 需要 `auxiliary_info`）
4. 模型权重是否已正确下载

### Q3: 如何只评估部分维度？

**A**: 在 `--dimension` 参数中只指定需要的维度：
```bash
python evaluate.py \
    --videos_path ./wan2.1_videos/organized/subject_consistency \
    --dimension subject_consistency background_consistency \
    --output_path ./evaluation_results/wan2.1
```

### Q4: 评估速度慢怎么办？

**A**:
1. 使用多 GPU：`torchrun --nproc_per_node=N evaluate.py ...`
2. 设置 `--load_ckpt_from_local=True` 避免重复下载模型
3. 只评估需要的维度，而不是全部 16 个维度

### Q5: 如何验证视频文件是否正确组织？

**A**: 运行以下脚本检查：

```python
import json
import os
from pathlib import Path

# 加载 prompt 数据
with open('vbench/VBench_full_info.json', 'r') as f:
    prompts_data = json.load(f)

# 检查维度
target_dim = "subject_consistency"
video_dir = f"./wan2.1_videos/organized/subject_consistency"

# 获取该维度的所有 prompt
target_prompts = []
for item in prompts_data:
    if target_dim in item['dimension']:
        target_prompts.append(item['prompt_en'])

print(f"需要 {len(target_prompts)} 个 prompt，每个 prompt 需要 5 个视频")
print(f"总共需要 {len(target_prompts) * 5} 个视频文件\n")

# 检查文件
missing_files = []
for prompt in target_prompts:
    for idx in range(5):
        video_name = f"{prompt}-{idx}.mp4"
        video_path = os.path.join(video_dir, video_name)
        if not os.path.exists(video_path):
            missing_files.append(video_path)

if missing_files:
    print(f"缺少 {len(missing_files)} 个视频文件:")
    for f in missing_files[:10]:  # 只显示前10个
        print(f"  - {f}")
    if len(missing_files) > 10:
        print(f"  ... 还有 {len(missing_files) - 10} 个文件")
else:
    print("✓ 所有视频文件都存在！")
```

---

## 完整工作流程示例

```bash
# 1. 创建目录结构
mkdir -p wan2.1_videos/{raw,organized}
mkdir -p evaluation_results/wan2.1

# 2. 使用 wan2.1 生成视频（需要根据实际 API 调整）
python generate_videos_with_wan2.1.py

# 3. 组织视频文件
python organize_videos.py

# 4. 运行评估
bash evaluate_wan2.1.sh

# 5. 查看结果
python view_results.py
```

---

## 注意事项

1. **视频质量**: 确保生成的视频质量足够，低质量视频可能影响评估结果
2. **Prompt 匹配**: 视频文件名中的 prompt 必须与 JSON 文件中的完全匹配（包括大小写、标点符号）
3. **文件数量**: 每个 prompt 需要 5 个视频，缺少视频会导致评估不完整
4. **存储空间**: 确保有足够的存储空间保存所有视频和评估结果
5. **GPU 内存**: 某些维度（如使用 GRIT/CenterNet2 的维度）可能需要较大的 GPU 内存

---

## 参考资源

- VBench 1.0 官方文档: `README.md`
- Prompt 列表: `vbench/VBench_full_info.json`
- 维度映射: `dimension_to_folder.json`
- 评估脚本: `evaluate.py`
