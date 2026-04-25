import os
import glob
import pandas as pd
from collections import Counter


def count_yolo_classes(label_dir):
    """统计单个文件夹中所有YOLO标签文件的类别数量"""
    class_counts = Counter()

    # 获取目录下所有的 txt 文件
    txt_files = glob.glob(os.path.join(label_dir, '*.txt'))

    for txt_file in txt_files:
        with open(txt_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) > 0:
                    class_id = int(parts[0])  # YOLO格式的第一个数字是类别ID
                    class_counts[class_id] += 1

    return class_counts


def analyze_dataset_distribution(train_dir, val_dir, class_names=None):
    """分析 train 和 val 文件夹的类别分布并生成报表"""

    print(f"正在扫描训练集标签路径: {train_dir}")
    train_counts = count_yolo_classes(train_dir)

    print(f"正在扫描验证集标签路径: {val_dir}")
    val_counts = count_yolo_classes(val_dir)

    # 获取所有的 class_id
    all_class_ids = set(train_counts.keys()).union(set(val_counts.keys()))

    data = []
    for class_id in sorted(all_class_ids):
        # 如果提供了类别名称列表，则映射名称；否则使用 "Class_ID"
        if class_names and class_id < len(class_names):
            name = class_names[class_id]
        else:
            name = f"Class_{class_id}"

        train_num = train_counts.get(class_id, 0)
        val_num = val_counts.get(class_id, 0)
        total_num = train_num + val_num

        data.append([class_id, name, train_num, val_num, total_num])

    # 转换为 DataFrame 以便展示和保存
    df = pd.DataFrame(data, columns=['Class_ID', 'Class_Name', 'Train_Instances', 'Val_Instances', 'Total_Instances'])

    # 按总样本数量降序排列，方便直接观察长尾分布
    df = df.sort_values(by='Total_Instances', ascending=False).reset_index(drop=True)

    return df


if __name__ == "__main__":
    # --- 用户配置区 ---
    # 替换为你的标签文件夹实际路径
    TRAIN_LABEL_DIR = "dataset/bvn/labels/train"
    VAL_LABEL_DIR = "dataset/bvn/labels/val"

    # 替换为你的 22 个鱼病类别名称（需按 yaml 文件中的顺序排列，从 0 开始）
    # 如果留空为 None，代码将只输出 Class_0, Class_1...
    CLASSES = [
        "Healthy Fish",
        "Parasitic Ulcer",
        "Bacterial Gill",
        # ... 补充完整的 22 个类别
    ]

    # --- 执行统计 ---
    try:
        df_result = analyze_dataset_distribution(TRAIN_LABEL_DIR, VAL_LABEL_DIR, class_names=CLASSES)

        print("\n=== 数据集类别分布统计结果 ===")
        print(df_result.to_string(index=False))

        # 导出为 CSV 文件
        output_csv = "dataset_class_distribution.csv"
        df_result.to_csv(output_csv, index=False)
        print(f"\n统计报表已成功导出至: {output_csv}")

    except FileNotFoundError as e:
        print(f"错误: 找不到路径。请检查文件夹路径是否正确。详细信息: {e}")